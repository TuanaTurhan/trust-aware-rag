import json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "scripts")
from metrics import match
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

gold = [json.loads(l)["answers"] for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]
N = len(gold)
def oku(ad):
    return open("data/popqa/output/%s_selfrag7b.txt" % ad).read().split("\n")
def dogru(preds):
    return np.array([bool(match(p, g)) for p, g in zip(preds, gold)]).astype(int)

ic, birlesik, web = dogru(oku("force2conf")), dogru(oku("force1")), dogru(oku("force0"))
Y = np.stack([web, birlesik, ic], axis=1)
kayit = json.load(open("data/popqa/output/craglog_selfrag7b.txt.flags.json"))
crag = np.array(kayit["flags"])
crag_vec = Y[np.arange(N), crag]
puan = np.array(kayit["scores"]).reshape(N, kayit["n_docs"])
ic_bilgi = [l.strip() for l in open("data/popqa/ref/correct")]
guven = json.load(open("data/popqa/output/force2conf_selfrag7b.txt.conf.json"))
cum = np.array([g["cum_logprob"] for g in guven])
ntok = np.array([max(g["n_tokens"], 1) for g in guven])
ort = cum / ntok

def rel_ozellik(satir, ic_m):
    dolu = satir[satir != -1.0]
    s = np.sort(satir)[::-1]
    return [s[0], s[1], s[0] - s[1], satir.mean(), (satir >= 0.592).sum(), (satir >= 0).sum(),
            (satir >= -0.995).sum(), (satir == -1.0).sum(), dolu.std() if len(dolu) > 1 else 0.0,
            len(ic_m.split())]
REL = np.array([rel_ozellik(puan[i], ic_bilgi[i]) for i in range(N)], dtype=float)
UNC = np.stack([ort, cum, ntok], axis=1).astype(float)
OZ = {"sadece relevance": REL, "sadece belirsizlik": UNC, "relevance + belirsizlik": np.hstack([REL, UNC])}

def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
def gb():
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)
def bootstrap(a, b, B=2000):
    idx = np.random.default_rng(0).integers(0, N, (B, N))
    f = 100 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
    return np.percentile(f, [2.5, 97.5])
def web_say(secim):
    return int((secim != 2).sum())

print("=== 0) Referans ===")
print("CRAG %.2f%% | web arama: %d | oracle %.2f%%" % (100 * crag_vec.mean(), web_say(crag), 100 * Y.max(axis=1).mean()))

print("\n=== 1) Sinyaller birbirini tamamliyor mu? (ic bilgi dogru mu, CV AUROC) ===")
print("Spearman korelasyonu (T5 en yuksek puan vs. belirsizlik): %.3f" % spearmanr(puan.max(axis=1), ort).correlation)
for isim, X in OZ.items():
    p = cross_val_predict(lr(), X, ic, cv=KFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    print("%-26s: AUROC %.3f" % (isim, roc_auc_score(ic, p)))

print("\n=== 2) Ogrenen politika (argmax P(dogru), 5-fold x 5 tohum) ===")
def politika(X, model_yap, tohum):
    tahmin = np.zeros((N, 3))
    for tr, te in KFold(5, shuffle=True, random_state=tohum).split(X):
        for a in range(3):
            m = model_yap()
            m.fit(X[tr], Y[tr, a])
            tahmin[te, a] = m.predict_proba(X[te])[:, 1]
    return tahmin.argmax(axis=1)
for isim, X in OZ.items():
    for mi, my in [("LR", lr), ("GB", gb)]:
        secimler = [politika(X, my, t) for t in range(5)]
        acc = [100 * Y[np.arange(N), s].mean() for s in secimler]
        lo, hi = bootstrap(Y[np.arange(N), secimler[0]], crag_vec)
        print("%-26s %s: %.2f%% +- %.2f | web arama: %4d | CRAG'e fark %%95 GA: [%+.2f, %+.2f]"
              % (isim, mi, np.mean(acc), np.std(acc), web_say(secimler[0]), lo, hi))

print("\n=== 3) Kademeli politika, esik CV ile secilir (egitim kisminda en iyi esik) ===")
def kaskad(yedek, tohum):
    sonuc = np.zeros(N, int)
    web_n = 0
    for tr, te in KFold(5, shuffle=True, random_state=tohum).split(ort):
        en_iyi = None
        for q in range(0, 101, 5):
            t = np.percentile(ort[tr], q) if q < 100 else np.inf
            a = np.where(ort[tr] >= t, ic[tr], yedek[tr]).mean()
            if en_iyi is None or a > en_iyi[0]:
                en_iyi = (a, t)
        emin = ort[te] >= en_iyi[1]
        sonuc[te] = np.where(emin, ic[te], yedek[te])
        web_n += int((~emin).sum())
    return sonuc, web_n
for yi, yedek in [("birlesik", birlesik), ("web", web)]:
    sonuclar = [kaskad(yedek, t) for t in range(5)]
    acc = [100 * s.mean() for s, _ in sonuclar]
    webs = [w for _, w in sonuclar]
    lo, hi = bootstrap(sonuclar[0][0], crag_vec)
    print("Belirsizlik -> %-8s: %.2f%% +- %.2f | web arama: %.0f +- %.0f | CRAG'e fark %%95 GA: [%+.2f, %+.2f]"
          % (yi, np.mean(acc), np.std(acc), np.mean(webs), np.std(webs), lo, hi))
