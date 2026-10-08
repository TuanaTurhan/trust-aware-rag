import json, sys
import numpy as np
sys.path.insert(0, "scripts")
from metrics import match
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# --- Veri: dogru cevaplar ve her aksiyonun cevaplari ---
gold = [json.loads(l)["answers"] for l in open("retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl")]
N = len(gold)
def oku(ad):
    return open("data/popqa/output/%s_selfrag7b.txt" % ad).read().split("\n")
def dogru_listesi(preds):
    return [bool(match(p, g)) for p, g in zip(preds, gold)]
# Y[i, a] = 1 ise, i. soruda a aksiyonu dogru cevap verdi (a: 0=web, 1=birlesik, 2=ic)
Y = np.stack([np.array(dogru_listesi(oku("force%d" % a))) for a in [0, 1, 2]], axis=1).astype(int)

# --- CRAG'in kayitli puanlari ve kararlari ---
kayit = json.load(open("data/popqa/output/craglog_selfrag7b.txt.flags.json"))
n = kayit["n_docs"]
puan = np.array(kayit["scores"]).reshape(N, n)
crag = np.array(kayit["flags"])
ic_bilgi = [l.strip() for l in open("data/popqa/ref/correct")]
assert len(ic_bilgi) == N

# --- Ozellikler: sadece aksiyondan ONCE bilinebilecek seyler ---
def ozellik(satir, ic):
    dolu = satir[satir != -1.0]
    s = np.sort(satir)[::-1]
    return [s[0], s[1], s[0] - s[1], satir.mean(),
            (satir >= 0.592).sum(), (satir >= 0).sum(), (satir >= -0.995).sum(),
            (satir == -1.0).sum(), dolu.std() if len(dolu) > 1 else 0.0,
            len(ic.split())]
X = np.array([ozellik(puan[i], ic_bilgi[i]) for i in range(N)], dtype=float)

def web_kullanimi(secim):
    return int(((secim == 0) | (secim == 1)).sum())

# --- Karsilastirma noktalari ---
print("=== Karsilastirma noktalari ===")
print("Her zaman birlesik      : %.2f%% | web arama: %d soru" % (100 * Y[:, 1].mean(), N))
print("CRAG (2 sabit esik)     : %.2f%% | web arama: %d soru" % (100 * Y[np.arange(N), crag].mean(), web_kullanimi(crag)))
print("Oracle (ust sinir)      : %.2f%%" % (100 * Y.max(axis=1).mean()))

# --- Ogrenen politika: her aksiyon icin P(dogru) tahmin et, en yuksegi sec ---
def politika(model_yap, tohum):
    tahmin = np.zeros((N, 3))
    for egitim, test in KFold(n_splits=5, shuffle=True, random_state=tohum).split(X):
        for a in range(3):
            m = model_yap()
            m.fit(X[egitim], Y[egitim, a])
            tahmin[test, a] = m.predict_proba(X[test])[:, 1]
    secim = tahmin.argmax(axis=1)
    return 100 * Y[np.arange(N), secim].mean(), secim

modeller = {
    "Lojistik regresyon": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Gradient boosting":  lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0),
}
print("\n=== Ogrenen politika (5-fold capraz dogrulama, 5 farkli bolme) ===")
for isim, yap in modeller.items():
    sonuclar = [politika(yap, t) for t in range(5)]
    dogruluklar = [s[0] for s in sonuclar]
    secim = sonuclar[0][1]
    print("%-20s: %.2f%% +- %.2f | secimler (ilk bolme): ic %d, birlesik %d, web %d | web arama: %d soru"
          % (isim, np.mean(dogruluklar), np.std(dogruluklar),
             (secim == 2).sum(), (secim == 1).sum(), (secim == 0).sum(), web_kullanimi(secim)))
