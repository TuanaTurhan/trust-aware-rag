import json, sys
import numpy as np
from collections import Counter
sys.path.insert(0, "scripts")
from metrics import match

veri = [json.loads(l) for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]
N = len(veri)
def oku(ad):
    return open("data/popqa/output/%s_selfrag7b.txt" % ad).read().split("\n")
def dogru(preds):
    return np.array([bool(match(p, v["answers"])) for p, v in zip(preds, veri)])
web = dogru(oku("force0"))
herhangi = web | dogru(oku("force1")) | dogru(oku("force2conf"))
dokumansiz = dogru(oku("noret"))

# Her soru icin: ilk 10 dokumandan kacinda dogru cevaplardan biri geciyor?
sayi = []
for v in veri:
    k = 0
    for c in v["ctxs"][:10]:
        metin = (c.get("title", "") + " " + c.get("text", "")).lower()
        if any(a.lower() in metin for a in v["answers"]):
            k += 1
    sayi.append(k)
sayi = np.array(sayi)

print("=== 1) Dogru cevap ilk 10 dokumanda geciyor mu? ===")
print("En az 1 dokumanda var (celiski uretilebilir): %d (%.1f%%)" % ((sayi > 0).sum(), 100 * (sayi > 0).mean()))
print("Hicbirinde yok (dogal eksik kanit)          : %d (%.1f%%)" % ((sayi == 0).sum(), 100 * (sayi == 0).mean()))

print("\n=== 2) Cevabi iceren dokuman sayisinin dagilimi ===")
for k, adet in sorted(Counter(sayi.tolist()).items()):
    print("%2d dokuman: %4d soru" % (k, adet))
print("En az 3 dokumanda var: %d | en az 5 dokumanda var: %d" % ((sayi >= 3).sum(), (sayi >= 5).sum()))

eksik = sayi == 0
print("\n=== 3) Eksik kanit sorularinda ne oluyor? (%d soru) ===" % eksik.sum())
print("Web aramasi dogru cevabi buluyor (SEARCH MORE adayi): %d" % (eksik & web).sum())
print("Hicbir aksiyon cozemiyor                           : %d" % (eksik & ~herhangi).sum())
print("  ...ve model dokumansiz da bilmiyor (dogal REJECT adayi): %d" % (eksik & ~herhangi & ~dokumansiz).sum())
