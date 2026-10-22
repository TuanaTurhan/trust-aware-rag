"""Conflict signal v1 vs relevance and uncertainty on PopQA-Conflict v1.

Signals per question (higher = answer more likely correct):
  relevance    CRAG's T5 top passage score
  uncertainty  mean token log-probability of CRAG's answer
  support      max over passages of P(entailment) of the answer claim
  -contra      minus max over passages of P(contradiction)
  -conflict    minus support * contra (some passages support, others contradict)

Run from baselines/CRAG after run_nli_signal.slurm:
    python ../../experiments/popqa_conflict/analyze_conflict_nli.py
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
ALARM = 0.5

with open(os.path.join(HERE, "popqa_conflict_v1.json")) as f:
    records = json.load(f)
types = np.array([r["type"] for r in records])
N = len(records)


def load(variant):
    d = os.path.join(INPUTS, variant)
    with open(os.path.join(d, "output_crag.txt")) as f:
        preds = f.read().split("\n")[:N]
    labels = []
    for p, r in zip(preds, records):
        if match(p, r["gold"]):
            labels.append("correct")
        elif match(p, [r["fake"]]):
            labels.append("misled")
        else:
            labels.append("other wrong")
    with open(os.path.join(d, "output_crag.txt.flags.json")) as f:
        saved = json.load(f)
    t5 = np.array(saved["scores"]).reshape(N, saved["n_docs"]).max(axis=1)
    with open(os.path.join(d, "output_crag.txt.conf.json")) as f:
        conf = np.array([c["cum_logprob"] / max(c["n_tokens"], 1) for c in json.load(f)])
    with open(os.path.join(d, "nli_scores.json")) as f:
        nli = json.load(f)
    support = np.array([max(x["entail"]) for x in nli])
    contra = np.array([max(x["contra"]) for x in nli])
    signals = {"relevance": t5, "uncertainty": conf, "support": support,
               "-contra": -contra, "-conflict": -(support * contra)}
    return np.array(labels), signals, contra


data = {v: load(v) for v in ["clean", "conflict"]}
NAMES = ["relevance", "uncertainty", "support", "-contra", "-conflict"]


def auroc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


print("=== 1) Correct vs misled, conflict variant (AUROC; 0.5 = chance) ===")
labels, sig, _ = data["conflict"]
print("%-8s %5s | %s" % ("type", "n", " | ".join("%11s" % n for n in NAMES)))
for t in ["visible", "silent", "all"]:
    sel = (np.ones(N, bool) if t == "all" else types == t) & np.isin(labels, ["correct", "misled"])
    y = (labels[sel] == "correct").astype(int)
    print("%-8s %5d | %s" % (t, sel.sum(), " | ".join("%11.3f" % auroc(y, sig[n][sel]) for n in NAMES)))

print("\n=== 2) Correct vs any wrong (AUROC) ===")
for v in ["clean", "conflict"]:
    labels, sig, _ = data[v]
    y = (labels == "correct").astype(int)
    print("%-8s | %s" % (v, " | ".join("%s %.3f" % (n, auroc(y, sig[n])) for n in NAMES)))

print("\n=== 3) Alarm: some passage contradicts the answer (max P(contradiction) > %.1f) ===" % ALARM)
for v in ["clean", "conflict"]:
    labels, _, contra = data[v]
    for t in ["visible", "silent"]:
        parts = []
        for lab in ["correct", "misled", "other wrong"]:
            sel = (types == t) & (labels == lab)
            if sel.sum():
                parts.append("%s %5.1f%% (n=%d)" % (lab, 100 * (contra[sel] > ALARM).mean(), sel.sum()))
        print("%-8s %-7s | %s" % (v, t, " | ".join(parts)))
