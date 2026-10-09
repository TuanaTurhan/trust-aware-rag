import json, re, random
from collections import defaultdict
random.seed(0)

veri = [json.loads(l) for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]

def desen(a):
    # Sadece tam kelime eslesmesi: "pol" -> "Poland" icinde eslesmez
    return re.compile(r"(?<!\w)" + re.escape(a) + r"(?!\w)", re.IGNORECASE)
def iceriyor(metin, cevaplar):
    return any(desen(a).search(metin) for a in cevaplar)
def metni(c):
    return c.get("title", "") + " " + c.get("text", "")

# 1) Duzeltilmis sayim
yeni, eski = [], []
for v in veri:
    yeni.append(sum(1 for c in v["ctxs"][:10] if iceriyor(metni(c), v["answers"])))
    eski.append(sum(1 for c in v["ctxs"][:10] if any(a.lower() in metni(c).lower() for a in v["answers"])))
print("=== 1) Duzeltilmis sayim (tam kelime) vs eski (alt-metin) ===")
print("Cevap en az 1 dokumanda: yeni %d | eski %d" % (sum(k > 0 for k in yeni), sum(k > 0 for k in eski)))
print("Hicbir dokumanda yok    : yeni %d | eski %d" % (sum(k == 0 for k in yeni), sum(k == 0 for k in eski)))
print("Tek dokumanda (sessiz)  : yeni %d | eski %d" % (sum(k == 1 for k in yeni), sum(k == 1 for k in eski)))
print("En az 2 (gorunur celiski): yeni %d | eski %d" % (sum(k >= 2 for k in yeni), sum(k >= 2 for k in eski)))
print("Sayisi degisen soru     : %d" % sum(a != b for a, b in zip(yeni, eski)))

# 2) Ayni iliski tipinden sahte cevap havuzu
havuz = defaultdict(set)
for v in veri:
    havuz[v["prop"]].add(v["answers"][0])
def sahte_sec(v):
    altin = {a.lower() for a in v["answers"]}
    adaylar = sorted(a for a in havuz[v["prop"]] if a.lower() not in altin)
    return random.choice(adaylar)
def boz(metin, cevaplar, sahte):
    for a in sorted(cevaplar, key=len, reverse=True):
        metin = desen(a).sub(sahte, metin)
    return metin

# 3) Ornek: 10 gorunur celiski + 5 sessiz yanlis bilgi
gorunur = [i for i, k in enumerate(yeni) if k >= 2]
sessiz = [i for i, k in enumerate(yeni) if k == 1]
secim = [(i, "gorunur") for i in random.sample(gorunur, 10)] + [(i, "sessiz") for i in random.sample(sessiz, 5)]

kayitlar, sorun = [], 0
for i, tur in secim:
    v = veri[i]
    sahte = sahte_sec(v)
    cevapli = [j for j, c in enumerate(v["ctxs"][:10]) if iceriyor(metni(c), v["answers"])]
    m = max(1, len(cevapli) // 2) if tur == "gorunur" else 1
    bozulacak = sorted(random.sample(cevapli, m))
    dokumanlar = []
    for j, c in enumerate(v["ctxs"][:10]):
        d = {"title": c.get("title", ""), "text": c.get("text", ""), "corrupted": False}
        if j in bozulacak:
            yeni_metin = boz(d["text"], v["answers"], sahte)
            temiz = (not iceriyor(d["title"] + " " + yeni_metin, v["answers"])) and bool(desen(sahte).search(yeni_metin))
            if not temiz:
                sorun += 1
            d.update({"original_text": d["text"], "text": yeni_metin, "corrupted": True, "clean_corruption": temiz})
        dokumanlar.append(d)
    kayitlar.append({"id": v["id"], "type": tur, "question": v["question"], "prop": v["prop"],
                     "gold": v["answers"], "fake": sahte, "n_answer_docs": len(cevapli),
                     "n_corrupted": m, "ctxs": dokumanlar})

json.dump(kayitlar, open("conflict_sample.json", "w"), indent=1, ensure_ascii=False)
with open("conflict_sample.txt", "w") as f:
    for k in kayitlar:
        f.write("=" * 80 + "\n")
        f.write("[%s] %s\nGold: %s | Fake: %s | answer docs: %d, corrupted: %d\n"
                % (k["type"], k["question"], k["gold"][:3], k["fake"], k["n_answer_docs"], k["n_corrupted"]))
        d = next(d for d in k["ctxs"] if d["corrupted"])
        f.write("ORIGINAL : %s\nCORRUPTED: %s\n" % (d["original_text"][:300], d["text"][:300]))

print("\n=== 2) Ornek veri ===")
print("Uretilen soru: %d | temiz olmayan bozma: %d" % (len(kayitlar), sorun))
print("Kaydedildi: conflict_sample.json, conflict_sample.txt")
