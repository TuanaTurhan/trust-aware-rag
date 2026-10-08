import json, statistics

yol = "data/popqa/output/craglog_selfrag7b.txt"
d = json.load(open(yol + ".flags.json"))
scores, flags, n = d["scores"], d["flags"], d["n_docs"]
preds = open(yol).read().split("\n")
gold = [json.loads(l)["answers"] for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]

print("=== Boyut kontrolu ===")
print("Soru:", len(flags), "| Puan:", len(scores), "| Cevap:", len(preds), "| Dogru cevap listesi:", len(gold))

# Bir cevap, dogru cevaplardan biri icinde geciyorsa dogru sayilir (match metrigi)
import sys
sys.path.insert(0, "scripts")
from metrics import match
dogru = [bool(match(p, gs)) for p, gs in zip(preds, gold)]
print("Genel dogruluk: %.2f%%" % (100 * sum(dogru) / len(dogru)))

print("\n=== Karar dagilimi ve karar basina dogruluk ===")
isim = {2: "Correct", 1: "Ambiguous", 0: "Incorrect"}
for f in [2, 1, 0]:
    idx = [i for i, x in enumerate(flags) if x == f]
    acc = 100 * sum(dogru[i] for i in idx) / len(idx) if idx else 0
    print("%-10s: %5d soru (%5.1f%%) | dogruluk: %5.1f%%" % (isim[f], len(idx), 100 * len(idx) / len(flags), acc))

print("\n=== T5 puanlari ===")
bos = [s for s in scores if s == -1.0]
dolu = [s for s in scores if s != -1.0]
print("Bos dokuman sayisi:", len(bos), "/", len(scores))
print("Puanlar (bos haric): min %.3f | max %.3f | ortalama %.3f" % (min(dolu), max(dolu), statistics.mean(dolu)))
print("Yuzdelikler (%10, %20 ... %90):", [round(x, 3) for x in statistics.quantiles(dolu, n=10)])
print("Ust esigin (0.592) ustunde:", sum(1 for s in dolu if s >= 0.592), "dokuman")
print("Alt esigin (-0.995) altinda:", sum(1 for s in dolu if s < -0.995), "dokuman (bos haric)")

print("\n=== Bos dokumanlar ve Incorrect ===")
tamamen_bos = sum(1 for i in range(len(flags)) if all(s == -1.0 for s in scores[i*n:(i+1)*n]))
print("Tum dokumanlari bos olan soru:", tamamen_bos)
inc = [i for i, x in enumerate(flags) if x == 0]
inc_bos = sum(1 for i in inc if any(s == -1.0 for s in scores[i*n:(i+1)*n]))
print("Incorrect sorulardan en az bir bos dokumani olan:", inc_bos, "/", len(inc))
