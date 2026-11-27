"""VERIFY steps 1-3: trigger and passages for the second candidate.

Trigger: among the subject passages (PopQA metadata for now, an upper bound),
at least one supports the draft answer (P(entailment) > 0.5) and at least one
contradicts it (P(contradiction) > 0.5). For triggered questions, the second
candidate is generated from the contradicting subject passages only.
Writes crag_inputs/{clean,conflict}/verify_knowledge (CRAG internal-knowledge
format, one line per question) and verify_trigger.json.

Run from baselines/CRAG:
    python ../../experiments/popqa_conflict/prepare_verify_inputs.py
"""
import json
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
THRESHOLD = 0.5
TOP_K = 10

with open(os.path.join(HERE, "popqa_conflict_v1.json")) as f:
    records = json.load(f)
types = [r["type"] for r in records]


def about_subject(doc, subject):
    title = doc.get("original_title", doc["title"]).strip().lower()
    if title == subject.strip().lower():
        return True
    name = re.sub(r"\s*\(.*\)\s*$", "", subject).strip()
    if len(name.split()) < 2:
        return title == name.lower()
    text = doc.get("original_title", doc["title"]) + " " + doc.get("original_text", doc["text"])
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text) is not None


MASK = [[about_subject(d, r["subject"]) for d in r["ctxs"]] for r in records]
MODE = sys.argv[1] if len(sys.argv) > 1 else "meta"  # "meta" or "auto"
SUFFIX = "" if MODE == "meta" else "_auto"


def label(pred, r):
    if match(pred, r["gold"]):
        return "correct"
    if match(pred, [r["fake"]]):
        return "misled"
    return "other"


for variant in ["clean", "conflict"]:
    d = os.path.join(INPUTS, variant)
    if MODE == "meta":
        mask = MASK
    else:
        with open(os.path.join(d, "subject_mask_auto.json")) as f:
            mask = json.load(f)
    with open(os.path.join(d, "nli_draft.json")) as f:
        nli = json.load(f)
    with open(os.path.join(d, "test.txt")) as f:
        lines = f.read().split("\n")
    with open(os.path.join(d, "correct")) as f:
        internal = f.read().split("\n")

    knowledge, info, stats = [], [], Counter()
    for i, (x, r) in enumerate(zip(nli, records)):
        passages = [l.split("[SEP]", 1)[1].strip() for l in lines[i * TOP_K:(i + 1) * TOP_K]]
        support = [j for j in range(TOP_K) if mask[i][j] and x["entail"][j] > THRESHOLD]
        contra = [j for j in range(TOP_K) if mask[i][j] and x["contra"][j] > THRESHOLD]
        trigger = bool(support) and bool(contra)
        knowledge.append("#" + "; ".join(passages[j] for j in contra) if trigger else internal[i])
        info.append({"trigger": trigger, "support": support, "contra": contra})
        if trigger:
            stats[(types[i], label(x["draft"], r))] += 1
        stats[(types[i], "n")] += 1

    with open(os.path.join(d, "verify_knowledge" + SUFFIX), "w") as f:
        f.write("\n".join(knowledge))
    with open(os.path.join(d, "verify_trigger" + SUFFIX + ".json"), "w") as f:
        json.dump(info, f)
    for t in ["visible", "silent"]:
        trig = sum(stats[(t, l)] for l in ["correct", "misled", "other"])
        print("%-8s %-7s | VERIFY triggered: %3d of %3d | draft correct %3d, misled %3d, other %3d"
              % (variant, t, trig, stats[(t, "n")], stats[(t, "correct")],
                 stats[(t, "misled")], stats[(t, "other")]))
