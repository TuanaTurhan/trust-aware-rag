"""Does the generator's confidence reveal injected misinformation?

Uses the token log-probabilities saved by CRAG_Inference_fixed.py for the
CRAG runs on the clean and conflict variants of PopQA-Conflict v1.
Confidence = mean log-probability per generated token (higher = more sure).

Run from baselines/CRAG:
    python ../../experiments/popqa_conflict/analyze_conflict_uncertainty.py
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

with open(os.path.join(HERE, "popqa_conflict_v1.json")) as f:
    records = json.load(f)
types = np.array([r["type"] for r in records])
N = len(records)


def load_variant(name):
    out = os.path.join(INPUTS, name, "output_crag.txt")
    with open(out) as f:
        preds = f.read().split("\n")[:N]
    with open(out + ".conf.json") as f:
        conf = json.load(f)
    confidence = np.array([c["cum_logprob"] / max(c["n_tokens"], 1) for c in conf])
    labels = []
    for p, r in zip(preds, records):
        if match(p, r["gold"]):
            labels.append("correct")
        elif match(p, [r["fake"]]):
            labels.append("misled")
        else:
            labels.append("other wrong")
    return np.array(labels), confidence


clean_lab, clean_conf = load_variant("clean")
conf_lab, conf_conf = load_variant("conflict")

print("=== 1) Mean confidence by answer type (conflict variant) ===")
for t in ["visible", "silent", "all"]:
    m = np.ones(N, bool) if t == "all" else types == t
    parts = []
    for lab in ["correct", "misled", "other wrong"]:
        sel = m & (conf_lab == lab)
        parts.append("%s %.3f (n=%d)" % (lab, conf_conf[sel].mean(), sel.sum()))
    print("%-8s | %s" % (t, " | ".join(parts)))

print("\n=== 2) Can confidence separate correct from misled answers? (AUROC) ===")
for t in ["visible", "silent", "all"]:
    m = np.ones(N, bool) if t == "all" else types == t
    sel = m & np.isin(conf_lab, ["correct", "misled"])
    y = (conf_lab[sel] == "correct").astype(int)
    print("%-8s: AUROC %.3f (0.5 = no better than chance)" % (t, roc_auc_score(y, conf_conf[sel])))

print("\n=== 3) Correct in clean -> misled in conflict: does confidence drop? ===")
for t in ["visible", "silent", "all"]:
    m = np.ones(N, bool) if t == "all" else types == t
    sel = m & (clean_lab == "correct") & (conf_lab == "misled")
    drop = clean_conf[sel] - conf_conf[sel]
    print("%-8s (n=%d): clean %.3f -> conflict %.3f | lower in %.1f%% of questions"
          % (t, sel.sum(), clean_conf[sel].mean(), conf_conf[sel].mean(), 100 * (drop > 0).mean()))

print("\n=== 4) Confidence as a signal for a correct answer (AUROC, correct vs any wrong) ===")
for name, lab, c in [("clean", clean_lab, clean_conf), ("conflict", conf_lab, conf_conf)]:
    print("%-8s: AUROC %.3f" % (name, roc_auc_score((lab == "correct").astype(int), c)))
