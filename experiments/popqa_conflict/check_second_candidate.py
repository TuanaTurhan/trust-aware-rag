"""Label the VERIFY second candidate (verify_alt.txt) on triggered questions.

For each variant (clean / conflict) and type (visible / silent), cross-tabulate
the draft label against the second-candidate label.
Labels: correct = contains a gold alias; misled = contains the fake answer
(and no gold alias); other = neither.
"""
import json

data = {q["id"]: q for q in json.load(open("popqa_conflict_v1.json"))}


def label(answer, q):
    a = answer.lower()
    if any(g.lower() in a for g in q["gold"]):
        return "correct"
    if q["fake"].lower() in a:
        return "misled"
    return "other"


LABELS = ["correct", "misled", "other"]

for v in ["clean", "conflict"]:
    D = f"crag_inputs/{v}/"
    index = json.load(open(D + "index.json"))
    trig = json.load(open(D + "verify_trigger.json"))
    draft = json.load(open(D + "nli_draft.json"))
    alt = open(D + "verify_alt.txt").read().split("\n")
    for t in ["visible", "silent"]:
        table = {d: {a: 0 for a in LABELS} for d in LABELS}
        same = n = 0
        for i, meta in enumerate(index):
            if meta["type"] != t or not trig[i]["trigger"]:
                continue
            q = data[meta["id"]]
            d_lab = label(draft[i]["draft"], q)
            a_lab = label(alt[i], q)
            table[d_lab][a_lab] += 1
            same += draft[i]["draft"].strip() == alt[i].strip()
            n += 1
        print(f"\n{v} / {t}: {n} triggered, second candidate identical to draft: {same}")
        print(f"  {'draft / second':<16}" + "".join(f"{a:>9}" for a in LABELS))
        for d in LABELS:
            print(f"  {d:<16}" + "".join(f"{table[d][a]:>9}" for a in LABELS))
