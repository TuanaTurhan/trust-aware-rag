"""5-fold cross-validation for Trust-Aware RAG v1 vs CRAG.

For each fold, thresholds are chosen on the other 4 folds (web
searches <= CRAG) and applied to this fold, so every question is
tested once with thresholds that never saw it. McNemar's exact test
compares each system with CRAG on the questions where they disagree.
"""
import random
from math import comb

from verify_decide import CONF_Q, REL_T, N, data, label, load, run, evaluate

K = 5


def tune(V, keep):
    confs = sorted(V[v]["conf"][i] for v in V
                   for i, m in enumerate(V[v]["index"]) if keep(m))
    crag_web = sum(evaluate(V[v], *run(V[v], "CRAG"), keep)[5] for v in V)
    best = None
    for cq in CONF_Q:
        conf_t = None if cq is None else confs[int(cq * len(confs))]
        for rt in REL_T:
            res = [evaluate(V[v], *run(V[v], "Ours", (conf_t, rt)), keep)
                   for v in ["clean", "conflict"]]
            mean = (res[0][1] + res[1][1]) / 2
            web = res[0][5] + res[1][5]
            if web <= crag_web and (best is None or mean > best[0]):
                best = (mean, conf_t, rt, cq)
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

ours = {v: (["" ] * N, [""] * N) for v in V}
print("chosen thresholds per fold (confidence quantile, relevance):")
for k in range(K):
    conf_t, rt, cq = tune(V, lambda m, k=k: fold[m["id"]] != k)
    print(f"  fold {k}: {cq}, {rt}")
    for v in V:
        ans, acts = run(V[v], "Ours", (conf_t, rt))
        for i, m in enumerate(V[v]["index"]):
            if fold[m["id"]] == k:
                ours[v][0][i], ours[v][1][i] = ans[i], acts[i]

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
