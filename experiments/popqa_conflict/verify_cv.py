"""5-fold cross-validation for Trust-Aware RAG v1 vs CRAG.

For each fold, the VERIFY margin and the USE thresholds are chosen on
the other 4 folds (clean + conflict questions, web searches <= CRAG;
best mean accuracy, then fewer misled, then fewer searches) and applied
to this fold, so tuning and testing never share questions.
McNemar's exact test compares each system with CRAG.
"""
import random
from math import comb

import verify_decide as vd
from verify_decide import CONF_Q, REL_T, N, load, run, evaluate

K = 5
MARGINS = [0.0, 0.05, 0.1, 0.2, 0.3]


def tune(V, keep):
    confs = sorted(V[v]["conf"][i] for v in V
                   for i, m in enumerate(V[v]["index"]) if keep(m))
    crag_web = sum(evaluate(V[v], *run(V[v], "CRAG"), keep)[5] for v in V)
    best = None
    for mg in MARGINS:
        vd.MARGIN = mg
        for cq in CONF_Q:
            conf_t = None if cq is None else confs[int(cq * len(confs))]
            for rt in REL_T:
                res = [evaluate(V[v], *run(V[v], "Ours", (conf_t, rt)), keep)
                       for v in ["clean", "conflict"]]
                acc = (res[0][1] + res[1][1]) / 2
                mis = (res[0][2] + res[1][2]) / 2
                web = res[0][5] + res[1][5]
                key = (acc, -mis, -web)
                if web <= crag_web and (best is None or key > best[0]):
                    best = (key, mg, conf_t, rt, cq)
    return best[1:]


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


V = {v: load(v) for v in ["clean", "conflict"]}
ids = sorted(m["id"] for m in V["clean"]["index"])
random.Random(0).shuffle(ids)
fold = {qid: j % K for j, qid in enumerate(ids)}

ours = {v: ([""] * N, [""] * N) for v in V}
print("chosen per fold (margin, confidence quantile, relevance):")
for k in range(K):
    mg, conf_t, rt, cq = tune(V, lambda m, k=k: fold[m["id"]] != k)
    print(f"  fold {k}: {mg}, {cq}, {rt}")
    vd.MARGIN = mg
    for v in V:
        ans, acts = run(V[v], "Ours", (conf_t, rt))
        for i, m in enumerate(V[v]["index"]):
            if fold[m["id"]] == k:
                ours[v][0][i], ours[v][1][i] = ans[i], acts[i]

vd.MARGIN = 0.05  # fixed margin for the CRAG+VERIFY ablation
print("\n=== All 748 questions (5-fold cross-validation) ===")
groups = [("clean", "all"), ("conflict", "visible"),
          ("conflict", "silent"), ("conflict", "all")]
for v, t in groups:
    keep = lambda m, t=t: t == "all" or m["type"] == t
    print(f"\n{v} / {t}")
    print(f"  {'policy':<12} {'n':>4} {'acc%':>6} {'misled%':>8} "
          f"{'fixed':>6} {'broken':>7} {'p':>6} {'web':>5}")
    for p in ["CRAG", "Draft only", "Always web", "Ours", "CRAG+VERIFY"]:
        out = ours[v] if p == "Ours" else run(V[v], p)
        n, acc, mis, fx, br, web = evaluate(V[v], *out, keep)
        pval = "" if p == "CRAG" else f"{mcnemar(fx, br):.3f}"
        print(f"  {p:<12} {n:>4} {acc:6.1f} {mis:8.1f} {fx:>6} {br:>7} "
              f"{pval:>6} {web:>5}")
