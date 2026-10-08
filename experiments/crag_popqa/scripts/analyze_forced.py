import json, sys
sys.path.insert(0, "scripts")
from metrics import match

gold = [json.loads(l)["answers"] for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]
N = len(gold)
def oku(ad):
    return open("data/popqa/output/%s_selfrag7b.txt" % ad).read().split("\n")
def dogru_listesi(preds):
    return [bool(match(p, g)) for p, g in zip(preds, gold)]

D = {k: dogru_listesi(oku("force%d" % k)) for k in [0, 1, 2]}
kayit = json.load(open("data/popqa/output/craglog_selfrag7b.txt.flags.json"))
crag_flags, scores, n = kayit["flags"], kayit["scores"], kayit["n_docs"]
isim = {2: "Correct(ic)", 1: "Ambiguous(birlesik)", 0: "Incorrect(web)"}

print("=== 1) Herkese ayni aksiyon ===")
for k in [2, 1, 0]:
    print("%-20s: %.2f%%" % (isim[k], 100 * sum(D[k]) / N))

crag_yeniden = [D[f][i] for i, f in enumerate(crag_flags)]
print("\n=== 2) Kontrol ===")
print("CRAG (zorla ciktilardan yeniden kuruldu): %.2f%%  (beklenen ~59.83)" % (100 * sum(crag_yeniden) / N))

oracle = [D[0][i] or D[1][i] or D[2][i] for i in range(N)]
print("\n=== 3) Oracle ===")
print("Her soru icin en iyi aksiyon: %.2f%%" % (100 * sum(oracle) / N))
print("Hicbir aksiyonun dogru bilemedigi soru:", sum(1 for x in oracle if not x))
for k in [2, 1, 0]:
    yalniz = sum(1 for i in range(N) if D[k][i] and not any(D[j][i] for j in [0, 1, 2] if j != k))
    print("Sadece %-20s dogru bildi: %d soru" % (isim[k], yalniz))
ic_web = sum(1 for i in range(N) if D[2][i] and not D[0][i])
web_ic = sum(1 for i in range(N) if D[0][i] and not D[2][i])
print("Ic bilgi dogru, web yanlis: %d | Web dogru, ic bilgi yanlis: %d" % (ic_web, web_ic))

print("\n=== 4a) CRAG'in karar grubuna gore her aksiyonun dogrulugu ===")
for f in [2, 1, 0]:
    idx = [i for i, x in enumerate(crag_flags) if x == f]
    satir = " | ".join("%s %5.1f%%" % (isim[k], 100 * sum(D[k][i] for i in idx) / len(idx)) for k in [2, 1, 0])
    print("CRAG=%-20s (%4d soru): %s | oracle %5.1f%%" % (isim[f], len(idx), satir, 100 * sum(oracle[i] for i in idx) / len(idx)))

def kararlar(ust, alt):
    sonuc = []
    for i in range(0, len(scores), n):
        grup = scores[i:i+n]
        sonuc.append(2 if any(s >= ust for s in grup) else (1 if any(s >= alt for s in grup) else 0))
    return sonuc

print("\n=== 4b) Esik degisince CRAG dogrulugu ===")
for alt in [-0.98, -0.99, -0.995, -0.999, -1.001, -1.01, -1.02]:
    k = kararlar(0.592, alt)
    print("ust 0.592  alt %7.3f | Incorrect %4d | dogruluk %.2f%%" % (alt, k.count(0), 100 * sum(D[f][i] for i, f in enumerate(k)) / N))
for ust in [0.0, 0.5, 0.592, 0.7, 0.9]:
    k = kararlar(ust, -0.995)
    print("ust %5.3f  alt  -0.995 | Correct %4d | dogruluk %.2f%%" % (ust, k.count(2), 100 * sum(D[f][i] for i, f in enumerate(k)) / N))
