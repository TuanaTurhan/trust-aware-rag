"""SEARCH MORE trigger analysis on PopQA-Conflict v1 (no GPU).

Two cues for silent misinformation:
  single source  at most 1 subject passage supports the answer (NLI entailment > 0.5)
  disagreement   the model's closed-book answer (no passages) does not mention
                 the answer given with passages (rough word-overlap check)
For each cue (and their combinations) the script reports how often it fires and
simulates a mini policy: use web knowledge when the cue fires, otherwise CRAG.

Run from baselines/CRAG:
    python ../../experiments/popqa_conflict/analyze_search_trigger.py
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
CLOSED_BOOK_PATH = "data/popqa/output/noret_selfrag7b.txt"
SUPPORT = 0.5
STOP = {"the", "a", "an", "of", "in", "is", "was", "and", "to", "for", "on", "at", "by",
        "his", "her", "its", "their", "as", "with", "from", "that", "this", "it"}

with open(os.path.join(HERE, "popqa_conflict_v1.json")) as f:
    records = json.load(f)
types = np.array([r["type"] for r in records])
N = len(records)
with open(os.path.join(INPUTS, "clean", "index.json")) as f:
    popqa_index = [x["popqa_index"] for x in json.load(f)]
with open(CLOSED_BOOK_PATH) as f:
    closed_all = f.read().split("\n")
closed_book = [closed_all[i] for i in popqa_index]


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


def words(text):
    text = re.sub(r"\[[^\]]*\]", " ", text).replace("</s>", " ").lower()
    return {w for w in re.findall(r"[a-z0-9]+", text) if w not in STOP and len(w) > 2}


def label(pred, r):
    if match(pred, r["gold"]):
        return "correct"
    if match(pred, [r["fake"]]):
        return "misled"
    return "other wrong"


def load(variant):
    d = os.path.join(INPUTS, variant)
    read = lambda name: open(os.path.join(d, name)).read().split("\n")[:N]
    crag, web = read("output_crag.txt"), read("output_force0.txt")
    with open(os.path.join(d, "output_crag.txt.flags.json")) as f:
        flags = np.array(json.load(f)["flags"])
    with open(os.path.join(d, "nli_scores.json")) as f:
        ent = np.array([x["entail"] for x in json.load(f)])
    n_support = (np.where(MASK, ent, 0) > SUPPORT).sum(axis=1)
    disagree = []
    for i, r in enumerate(records):
        key = words(crag[i]) - words(r["question"])
        disagree.append(len(key) > 0 and not (key & words(closed_book[i])))
    return {
        "crag": np.array([label(p, r) for p, r in zip(crag, records)]),
        "web": np.array([label(p, r) for p, r in zip(web, records)]),
        "flags": flags,
        "single": n_support <= 1,
        "disagree": np.array(disagree),
    }


data = {v: load(v) for v in ["clean", "conflict"]}
for v in data:
    data[v]["single AND disagree"] = data[v]["single"] & data[v]["disagree"]
    data[v]["single OR disagree"] = data[v]["single"] | data[v]["disagree"]
CUES = ["single", "disagree", "single AND disagree", "single OR disagree"]


def pct(mask, sel):
    return 100 * (mask & sel).sum() / max(sel.sum(), 1)


print("=== 1) How often each cue fires (%) ===")
groups = [("clean, all", "clean", np.ones(N, bool), None),
          ("conflict silent, CRAG correct", "conflict", types == "silent", "correct"),
          ("conflict silent, CRAG misled", "conflict", types == "silent", "misled"),
          ("conflict visible, CRAG misled", "conflict", types == "visible", "misled")]
print("%-32s %4s | %s" % ("group", "n", " | ".join("%19s" % c for c in CUES)))
for name, v, sel, lab in groups:
    if lab:
        sel = sel & (data[v]["crag"] == lab)
    print("%-32s %4d | %s" % (name, sel.sum(), " | ".join("%18.1f%%" % pct(data[v][c], sel) for c in CUES)))

print("\n=== 2) Mini policy: web if the cue fires, otherwise CRAG (correct % / misled %) ===")
print("%-22s | %-15s | %-15s | %-15s | %-15s | %s" % ("policy", "clean all", "conflict all", "conflict vis.", "conflict silent", "web searches (clean / conflict)"))
for name in ["CRAG", "always web"] + CUES:
    cells, searches = [], []
    for v in ["clean", "conflict"]:
        dv = data[v]
        if name == "CRAG":
            use_web = np.zeros(N, bool)
        elif name == "always web":
            use_web = np.ones(N, bool)
        else:
            use_web = dv[name]
        final = np.where(use_web, dv["web"], dv["crag"])
        searches.append(int((use_web | (dv["flags"] != 2)).sum()))
        for t in (["all"] if v == "clean" else ["all", "visible", "silent"]):
            sel = np.ones(N, bool) if t == "all" else types == t
            cells.append("%5.1f / %4.1f" % (pct(final == "correct", sel), pct(final == "misled", sel)))
    print("%-22s | %-15s | %-15s | %-15s | %-15s | %d / %d" % (name, *cells, *searches))
