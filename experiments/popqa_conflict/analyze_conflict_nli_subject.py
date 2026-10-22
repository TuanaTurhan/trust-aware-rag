"""Conflict signal v1, restricted to passages about the question's subject.

Same NLI scores as analyze_conflict_nli.py, but support / contradiction are
taken only over passages that are about the subject entity (title equals
PopQA's s_wiki_title, or the subject name appears in the passage; one-word
names need a title match), the same rule used to build PopQA-Conflict.
Passages about other entities add spurious contradictions.

Run from baselines/CRAG:
    python ../../experiments/popqa_conflict/analyze_conflict_nli_subject.py
"""
import json
import os
import re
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


def about_subject(doc, subject):
    title = doc.get("original_title", doc["title"]).strip().lower()
    if title == subject.strip().lower():
        return True
    name = re.sub(r"\s*\(.*\)\s*$", "", subject).strip()
    if len(name.split()) < 2:
        return title == name.lower()
    text = doc.get("original_title", doc["title"]) + " " + doc.get("original_text", doc["text"])
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text) is not None


MASK = np.array([[about_subject(d, r["subject"]) for d in r["ctxs"]] for r in records])
print("Passages about the subject per question: mean %.1f of 10" % MASK.sum(axis=1).mean())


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
    with open(os.path.join(d, "nli_scores.json")) as f:
        nli = json.load(f)
    ent = np.array([x["entail"] for x in nli])
    con = np.array([x["contra"] for x in nli])
    out = {}
    for scope, m in [("all passages", np.ones_like(MASK)), ("subject passages", MASK)]:
        support = np.where(m, ent, 0).max(axis=1)
        contra = np.where(m, con, 0).max(axis=1)
        out[scope] = (support, contra, support * contra)
    return np.array(labels), out


data = {v: load(v) for v in ["clean", "conflict"]}


def auroc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


print("\n=== 1) Correct vs misled, conflict variant (AUROC of -conflict / -contra) ===")
labels, sig = data["conflict"]
for scope in ["all passages", "subject passages"]:
    _, contra, conflict = sig[scope]
    parts = []
    for t in ["visible", "silent", "all"]:
        sel = (np.ones(N, bool) if t == "all" else types == t) & np.isin(labels, ["correct", "misled"])
        y = (labels[sel] == "correct").astype(int)
        parts.append("%s %.3f / %.3f" % (t, auroc(y, -conflict[sel]), auroc(y, -contra[sel])))
    print("%-16s | %s" % (scope, " | ".join(parts)))

print("\n=== 2) Alarm rate: max P(contradiction) > %.1f ===" % ALARM)
for scope in ["all passages", "subject passages"]:
    print("-- %s --" % scope)
    for v in ["clean", "conflict"]:
        labels, sig = data[v]
        contra = sig[scope][1]
        for t in ["visible", "silent"]:
            parts = []
            for lab in ["correct", "misled"]:
                sel = (types == t) & (labels == lab)
                if sel.sum():
                    parts.append("%s %5.1f%% (n=%d)" % (lab, 100 * (contra[sel] > ALARM).mean(), sel.sum()))
            print("%-8s %-7s | %s" % (v, t, " | ".join(parts)))
