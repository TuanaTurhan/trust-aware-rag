"""CRAG on PopQA-Conflict v1: clean vs conflict variant.

Every answer is labelled
  correct      contains a gold answer (CRAG's match metric)
  misled       contains the injected fake answer and no gold answer
  other wrong  anything else
Results are reported per variant and conflict type, together with CRAG's
action distribution (does the evaluator notice the misinformation?).

Run from baselines/CRAG after run_conflict_popqa.slurm has finished:
    python ../../experiments/popqa_conflict/analyze_conflict_results.py
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
ACTION_NAMES = {2: "Correct", 1: "Ambiguous", 0: "Incorrect"}

with open(os.path.join(HERE, "popqa_conflict_v1.json")) as f:
    records = json.load(f)
types = [r["type"] for r in records]
N = len(records)


def load_variant(name):
    out = os.path.join(INPUTS, name, "output_crag.txt")
    with open(out) as f:
        preds = f.read().split("\n")[:N]
    with open(out + ".flags.json") as f:
        flags = json.load(f)["flags"]
    labels = []
    for p, r in zip(preds, records):
        if match(p, r["gold"]):
            labels.append("correct")
        elif match(p, [r["fake"]]):
            labels.append("misled")
        else:
            labels.append("other wrong")
    return labels, flags


def pct(count, total):
    return 100 * count / total if total else 0.0


results = {v: load_variant(v) for v in ["clean", "conflict"]}

print("=== Answers (%) ===")
print("variant   type        n | correct   misled  other wrong")
for v, (labels, _) in results.items():
    for t in ["visible", "silent", "all"]:
        idx = [i for i in range(N) if t == "all" or types[i] == t]
        c = Counter(labels[i] for i in idx)
        print("%-9s %-8s %4d | %6.1f%%  %6.1f%%  %6.1f%%"
              % (v, t, len(idx), pct(c["correct"], len(idx)),
                 pct(c["misled"], len(idx)), pct(c["other wrong"], len(idx))))

print("\n=== CRAG actions (%) ===")
for v, (_, flags) in results.items():
    for t in ["visible", "silent"]:
        idx = [i for i in range(N) if types[i] == t]
        c = Counter(flags[i] for i in idx)
        parts = ["%s %5.1f%%" % (ACTION_NAMES[a], pct(c[a], len(idx))) for a in [2, 1, 0]]
        print("%-9s %-8s | %s" % (v, t, " | ".join(parts)))

print("\n=== From clean to conflict (questions correct in the clean variant) ===")
clean_labels = results["clean"][0]
conflict_labels = results["conflict"][0]
for t in ["visible", "silent"]:
    idx = [i for i in range(N) if types[i] == t and clean_labels[i] == "correct"]
    c = Counter(conflict_labels[i] for i in idx)
    print("%-8s (%d questions): still correct %.1f%% | misled %.1f%% | other wrong %.1f%%"
          % (t, len(idx), pct(c["correct"], len(idx)),
             pct(c["misled"], len(idx)), pct(c["other wrong"], len(idx))))
