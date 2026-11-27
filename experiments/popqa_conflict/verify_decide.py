"""Trust-Aware RAG v1 on PopQA-Conflict and comparison with CRAG.

Triggered questions -> VERIFY (steps 4-5):
  score = mean NLI (entail - contra) over the subject passages that
  support or contradict the draft + BETA * closed-book agreement.
  (Relevance weighting was worse: see verify_results_all10.txt.)
  Clear winner (> MARGIN) -> answer, else SEARCH MORE.
Other questions -> USE if sufficient, confident and relevant,
  else SEARCH MORE (web answer = CRAG output_force0).
Thresholds are chosen on a 20% dev split with web searches <= CRAG;
results are reported on the other 80%.
"""
import json
import os
import random
from collections import Counter

BETA = 0.1
MARGIN = 0.05
CONF_Q = [None, 0.1, 0.25, 0.5]   # quantile of draft confidence
REL_T = [None, 0.0, 0.5]          # min of the best T5 score
N = 748
SUBJECT_MODE = os.environ.get("SUBJECT_MODE", "meta")  # meta, auto, auto_search
SFX = "" if SUBJECT_MODE == "meta" else "_auto"

data = {q["id"]: q for q in json.load(open("popqa_conflict_v1.json"))}


def label(answer, q):
    a = answer.lower()
    if any(g.lower() in a for g in q["gold"]):
        return "correct"
    if q["fake"].lower() in a:
        return "misled"
    return "other"


def lines(path):
    return open(path).read().split("\n")[:N]


def load_flags(path):
    d = json.load(open(path))
    scores = flags = None
    for v in d.values():
        if isinstance(v, list) and len(v) == 10 * N:
            scores = v
        elif isinstance(v, list) and len(v) == N:
            flags = v
    return scores, flags


def load(v):
    D = f"crag_inputs/{v}/"
    V = {"index": json.load(open(D + "index.json")),
         "trig": json.load(open(D + "verify_trigger" + SFX + ".json")),
         "nd": json.load(open(D + "nli_draft.json")),
         "na": json.load(open(D + "nli_alt" + SFX + ".json")),
         "alt": lines(D + "verify_alt" + SFX + ".txt"),
         "web": lines(D + "output_force0.txt"),
         "crag": lines(D + "output_crag.txt")}
    V["draft"] = [x["draft"] for x in V["nd"]]
    conf = json.load(open(D + "output_force2.txt.conf.json"))
    V["conf"] = [c["cum_logprob"] / max(1, c["n_tokens"]) for c in conf]
    V["rel"], _ = load_flags(D + "output_force2.txt.flags.json")
    _, flags = load_flags(D + "output_crag.txt.flags.json")
    V["crag_web"] = [f in (0, 1) for f in flags]
    V["fallback"] = (json.load(open(D + "subject_fallback_auto.json"))
                     if SUBJECT_MODE == "auto_search" else [False] * N)
    return V


def verify(V, i):
    """Steps 4-5 for a triggered question -> (answer, action)."""
    if V["alt"][i].strip() == V["draft"][i].strip():
        return V["draft"][i], "use"
    subj = set(V["trig"][i]["support"]) | set(V["trig"][i]["contra"])

    def score(n):
        nli = sum(n["entail"][k] - n["contra"][k] for k in subj) / len(subj)
        cb = n.get("cb_entail", 0) - n.get("cb_contra", 0)
        return nli + BETA * cb

    diff = score(V["na"][i]) - score(V["nd"][i])
    if diff > MARGIN:
        return V["alt"][i], "verify"
    if diff < -MARGIN:
        return V["draft"][i], "verify"
    return V["web"][i], "search"


def ours(V, i, conf_t, rel_t):
    if V["fallback"][i]:  # no passage mentions the subject -> SEARCH MORE
        return V["web"][i], "search"
    if V["trig"][i]["trigger"]:
        return verify(V, i)
    sufficient = len(V["trig"][i]["support"]) > 0
    confident = conf_t is None or V["conf"][i] >= conf_t
    relevant = rel_t is None or max(V["rel"][10 * i:10 * i + 10]) >= rel_t
    if sufficient and confident and relevant:
        return V["draft"][i], "use"
    return V["web"][i], "search"


def crag_verify(V, i):
    if V["trig"][i]["trigger"]:
        return verify(V, i)
    return V["crag"][i], "search" if V["crag_web"][i] else "use"


def run(V, policy, params=None):
    """Return (answers, actions) for all questions."""
    if policy == "CRAG":
        acts = ["search" if w else "use" for w in V["crag_web"]]
        return V["crag"], acts
    if policy == "Draft only":
        return V["draft"], ["use"] * N
    if policy == "Always web":
        return V["web"], ["search"] * N
    if policy == "Ours":
        out = [ours(V, i, *params) for i in range(N)]
    else:
        out = [crag_verify(V, i) for i in range(N)]
    return [a for a, _ in out], [act for _, act in out]


def evaluate(V, ans, acts, keep):
    crag = V["crag"]
    n = acc = mis = fixed = broken = web = 0
    for i, meta in enumerate(V["index"]):
        if not keep(meta):
            continue
        q = data[meta["id"]]
        lab, lab_c = label(ans[i], q), label(crag[i], q)
        n += 1
        acc += lab == "correct"
        mis += lab == "misled"
        fixed += lab == "correct" and lab_c != "correct"
        broken += lab != "correct" and lab_c == "correct"
        web += acts[i] == "search"
    return n, 100 * acc / n, 100 * mis / n, fixed, broken, web


if __name__ == "__main__":
    V = {v: load(v) for v in ["clean", "conflict"]}
    ids = sorted(m["id"] for m in V["clean"]["index"])
    dev = set(random.Random(0).sample(ids, round(0.2 * N)))
    on_dev = lambda meta: meta["id"] in dev
    on_test = lambda meta: meta["id"] not in dev

    # ---- choose thresholds on DEV (web searches must be <= CRAG) ----
    dev_conf = sorted(V[v]["conf"][i] for v in V
                      for i, m in enumerate(V[v]["index"]) if on_dev(m))
    crag_web_dev = sum(evaluate(V[v], *run(V[v], "CRAG"), on_dev)[5] for v in V)
    print(f"=== DEV: thresholds (CRAG web searches on dev: {crag_web_dev}) ===")
    print(f"{'conf_q':>6} {'rel_t':>6} | {'clean':>6} {'conflict':>8} {'mean':>6} {'web':>5}")
    best = None
    for cq in CONF_Q:
        conf_t = None if cq is None else dev_conf[int(cq * len(dev_conf))]
        for rt in REL_T:
            res = [evaluate(V[v], *run(V[v], "Ours", (conf_t, rt)), on_dev)
                   for v in ["clean", "conflict"]]
            mean = (res[0][1] + res[1][1]) / 2
            web = res[0][5] + res[1][5]
            print(f"{str(cq):>6} {str(rt):>6} | {res[0][1]:6.1f} "
                  f"{res[1][1]:8.1f} {mean:6.1f} {web:>5}")
            if web <= crag_web_dev and (best is None or mean > best[0]):
                best = (mean, cq, conf_t, rt)
    _, cq, conf_t, rt = best
    print(f"chosen: confidence quantile {cq}, relevance threshold {rt}")

    # ---- results on TEST ----
    print("\n=== TEST results (80% of questions) ===")
    policies = ["CRAG", "Draft only", "Always web", "Ours", "CRAG+VERIFY"]
    groups = [("clean", "all"), ("conflict", "visible"),
              ("conflict", "silent"), ("conflict", "all")]
    for v, t in groups:
        keep = (lambda meta, t=t: on_test(meta)
                and (t == "all" or meta["type"] == t))
        print(f"\n{v} / {t}")
        print(f"  {'policy':<12} {'n':>4} {'acc%':>6} {'misled%':>8} "
              f"{'fixed':>6} {'broken':>7} {'web':>5}")
        for p in policies:
            res = evaluate(V[v], *run(V[v], p, (conf_t, rt)), keep)
            n, acc, mis, fx, br, web = res
            print(f"  {p:<12} {n:>4} {acc:6.1f} {mis:8.1f} {fx:>6} {br:>7} {web:>5}")

    print("\nOurs: actions on TEST")
    for v in V:
        _, acts = run(V[v], "Ours", (conf_t, rt))
        c = Counter(a for a, m in zip(acts, V[v]["index"]) if on_test(m))
        print(f"  {v:<9}", dict(c))
