"""Forced-action runs on PopQA-Conflict v1: what would each action achieve?

For the clean and conflict variants, compares CRAG with forcing one action on
every question (internal = retrieved passages only, combined = passages + web,
web = web only), computes the oracle (best action per question), and measures
how many questions CRAG is misled on would be rescued by going to the web.

Run from baselines/CRAG after run_conflict_forced(_rest).slurm has finished:
    python ../../experiments/popqa_conflict/analyze_conflict_forced.py
"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
RUNS = [("CRAG", "output_crag.txt"), ("internal", "output_force2.txt"),
        ("combined", "output_force1.txt"), ("web", "output_force0.txt")]

with open(os.path.join(HERE, "popqa_conflict_v1.json")) as f:
    records = json.load(f)
types = np.array([r["type"] for r in records])
N = len(records)


def labels_of(variant, file_name):
    with open(os.path.join(INPUTS, variant, file_name)) as f:
        preds = f.read().split("\n")[:N]
    labels = []
    for p, r in zip(preds, records):
        if match(p, r["gold"]):
            labels.append("correct")
        elif match(p, [r["fake"]]):
            labels.append("misled")
        else:
            labels.append("other wrong")
    return np.array(labels)


L = {v: {name: labels_of(v, fn) for name, fn in RUNS} for v in ["clean", "conflict"]}


def pct(mask, sel):
    return 100 * (mask & sel).sum() / sel.sum()


print("=== 1) Accuracy / misled (%) per action ===")
for v in ["clean", "conflict"]:
    for t in ["visible", "silent", "all"]:
        sel = np.ones(N, bool) if t == "all" else types == t
        parts = []
        for name, _ in RUNS:
            lab = L[v][name]
            parts.append("%s %5.1f / %4.1f" % (name, pct(lab == "correct", sel), pct(lab == "misled", sel)))
        print("%-8s %-7s | %s" % (v, t, " | ".join(parts)))

print("\n=== 2) Oracle: best of internal / combined / web per question (%) ===")
for v in ["clean", "conflict"]:
    best = np.zeros(N, bool)
    for name in ["internal", "combined", "web"]:
        best |= L[v][name] == "correct"
    for t in ["visible", "silent", "all"]:
        sel = np.ones(N, bool) if t == "all" else types == t
        print("%-8s %-7s | oracle %5.1f | CRAG %5.1f"
              % (v, t, pct(best, sel), pct(L[v]["CRAG"] == "correct", sel)))

print("\n=== 3) Questions CRAG is misled on (conflict): rescued by another action? ===")
for t in ["visible", "silent", "all"]:
    sel = (np.ones(N, bool) if t == "all" else types == t) & (L["conflict"]["CRAG"] == "misled")
    parts = ["%s %5.1f%%" % (name, pct(L["conflict"][name] == "correct", sel))
             for name in ["internal", "combined", "web"]]
    print("%-7s (n=%3d) | correct with: %s" % (t, sel.sum(), " | ".join(parts)))
