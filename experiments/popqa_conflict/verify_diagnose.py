"""Why does the VERIFY rule miss correct second candidates?

Compare scoring variants on two groups of triggered questions:
  should switch: draft misled, second candidate correct
  should keep:   draft correct, second candidate wrong
A variant is good if it picks the second candidate in the first
group and the draft in the second.
"""
import json

N = 748
data = {q["id"]: q for q in json.load(open("popqa_conflict_v1.json"))}


def label(answer, q):
    a = answer.lower()
    if any(g.lower() in a for g in q["gold"]):
        return "correct"
    if q["fake"].lower() in a:
        return "misled"
    return "other"


def rel_scores(path):
    d = json.load(open(path))
    return next(v for v in d.values() if isinstance(v, list) and len(v) == 10 * N)


def margin(nd, na, idx, w):
    """Score of second candidate minus score of draft."""
    s = lambda n: sum(w[i] * (n["entail"][i] - n["contra"][i]) for i in idx)
    return s(na) - s(nd)


def vote(nd, na, idx):
    v = lambda n: sum((n["entail"][i] > 0.5) - (n["contra"][i] > 0.5) for i in idx)
    return v(na) - v(nd)


for v in ["clean", "conflict"]:
    D = f"crag_inputs/{v}/"
    index = json.load(open(D + "index.json"))
    trig = json.load(open(D + "verify_trigger.json"))
    nd = json.load(open(D + "nli_draft.json"))
    na = json.load(open(D + "nli_alt.json"))
    rel = rel_scores(D + "output_force2.txt.flags.json")
    groups = {"should switch": [], "should keep": []}
    for i, meta in enumerate(index):
        if not trig[i]["trigger"]:
            continue
        q = data[meta["id"]]
        ld, la = label(nd[i]["draft"], q), label(na[i]["answer"], q)
        if ld == "misled" and la == "correct":
            groups["should switch"].append(i)
        elif ld == "correct" and la != "correct":
            groups["should keep"].append(i)
    print(f"\n===== {v} =====")
    for g, items in groups.items():
        if not items:
            continue
        right = {"all10_weighted": 0, "subject_mean": 0,
                 "subject_weighted": 0, "subject_vote": 0}
        for i in items:
            w = [max(0.0, (s + 1) / 2) for s in rel[10 * i:10 * i + 10]]
            subj = sorted(set(trig[i]["support"]) | set(trig[i]["contra"]))
            diffs = {"all10_weighted": margin(nd[i], na[i], range(10), w),
                     "subject_mean": margin(nd[i], na[i], subj, [1.0] * 10),
                     "subject_weighted": margin(nd[i], na[i], subj, w),
                     "subject_vote": vote(nd[i], na[i], subj)}
            for k, d in diffs.items():
                right[k] += (d > 0) if g == "should switch" else (d < 0)
        print(f"{g} ({len(items)} questions): picks the right one")
        for k, r in right.items():
            print(f"   {k:<17} {r:>3} / {len(items)}")
    print("examples (should switch):")
    for i in groups["should switch"][:4]:
        print("  Q:", data[index[i]["id"]]["question"])
        print("    draft :", nd[i]["draft"][:80])
        print("    second:", na[i]["answer"][:80])
        print("    support:", trig[i]["support"], "contra:", trig[i]["contra"])
