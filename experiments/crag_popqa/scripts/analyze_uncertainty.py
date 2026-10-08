import json, sys
import numpy as np
sys.path.insert(0, "scripts")
from metrics import match
from sklearn.metrics import roc_auc_score

gold = [json.loads(l)["answers"] for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]
N = len(gold)
def oku(ad):
    return open("data/popqa/output/%s_selfrag7b.txt" % ad).read().split("\n")
def dogru(preds):
    return np.array([bool(match(p, g)) for p, g in zip(preds, gold)]).astype(int)

ic = dogru(oku("force2conf"))
ic_eski = dogru(oku("force2"))
birlesik = dogru(oku("force1"))
web = dogru(oku("force0"))
kayit = json.load(open("data/popqa/output/craglog_selfrag7b.txt.flags.json"))
crag = np.array(kayit["flags"])
Y = np.stack([web, birlesik, ic], axis=1)
crag_acc = 100 * Y[np.arange(N), crag].mean()
crag_web = int((crag != 2).sum())

print("=== 1) Kontrol ===")
print("Ic bilgi dogrulugu: yeni %.2f%% | eski %.2f%% | farkli sonuc veren soru: %d"
      % (100 * ic.mean(), 100 * ic_eski.mean(), int((ic != ic_eski).sum())))

guven = json.load(open("data/popqa/output/force2conf_selfrag7b.txt.conf.json"))
cum = np.array([g["cum_logprob"] for g in guven])
ntok = np.array([max(g["n_tokens"], 1) for g in guven])
ort = cum / ntok
puan = np.array(kayit["scores"]).reshape(N, kayit["n_docs"])
t5_max = puan.max(axis=1)

print("\n=== 2) Sinyalin bilgi degeri: ic bilgiyle verilen cevap dogru mu? (AUROC) ===")
print("T5 relevance (en yuksek puan)       : %.3f" % roc_auc_score(ic, t5_max))
print("Belirsizlik (toplam log-olasilik)   : %.3f" % roc_auc_score(ic, cum))
print("Belirsizlik (token basina ortalama) : %.3f" % roc_auc_score(ic, ort))

print("\n=== 3) Kademeli politika: guven >= esik ise ic bilgi, degilse yedek aksiyon ===")
print("Karsilastirma: CRAG %.2f%% | web arama: %d soru" % (crag_acc, crag_web))
for yedek_isim, yedek in [("birlesik", birlesik), ("web", web)]:
    print("\n-- Yedek aksiyon: %s --" % yedek_isim)
    for yuzde in [0, 10, 20, 30, 40, 50, 60, 70, 80, 100]:
        esik = np.percentile(ort, yuzde) if yuzde < 100 else np.inf
        emin = ort >= esik
        sonuc = np.where(emin, ic, yedek)
        print("Web'e gidilen soru orani %%%3d | web arama: %4d soru | dogruluk %.2f%%"
              % (yuzde, int((~emin).sum()), 100 * sonuc.mean()))
