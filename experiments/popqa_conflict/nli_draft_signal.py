"""NLI signals for the draft answer (v1 step 1) on PopQA-Conflict v1.

Draft answer = the internal-only answer (output_force2.txt). For each question
and variant:
  entail / contra   P(entailment), P(contradiction) of the draft claim for each
                    of the 10 passages (premise = passage)
  cb_entail / cb_contra  same, with the model's closed-book answer as premise
The claim is: The answer to the question "<question>" is <answer>.

Run from baselines/CRAG on a GPU node (see run_nli_draft.slurm):
    python ../../experiments/popqa_conflict/nli_draft_signal.py
Writes crag_inputs/{clean,conflict}/nli_draft.json
"""
import json
import os
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
MODEL = "/work/pi_ssahoo1_quinnipiac_edu/Tuana/models/nli_deberta_v3_large"
CLOSED_BOOK_PATH = "data/popqa/output/noret_selfrag7b.txt"
TOP_K = 10
BATCH = 32
MAX_WORDS = 40


def clean(text):
    """Remove Self-RAG reflection tokens (e.g. [Relevant]) and end tokens."""
    text = re.sub(r"\[[^\]]*\]", " ", text).replace("</s>", " ")
    return " ".join(text.split()[:MAX_WORDS])


def read_lines(path):
    with open(path) as f:
        return f.read().split("\n")


tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).half().cuda().eval()
ENTAIL = model.config.label2id["entailment"]
CONTRA = model.config.label2id["contradiction"]


def nli(premises, hypotheses):
    """P(entailment), P(contradiction) for each pair; empty premises give 0, 0."""
    ent, con = [], []
    for s in range(0, len(premises), BATCH):
        p, h = premises[s:s + BATCH], hypotheses[s:s + BATCH]
        enc = tok(p, h, truncation="only_first", max_length=512,
                  padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            probs = model(**enc).logits.float().softmax(-1).cpu()
        for prem, pr in zip(p, probs):
            empty = len(prem.split()) < 4
            ent.append(0.0 if empty else float(pr[ENTAIL]))
            con.append(0.0 if empty else float(pr[CONTRA]))
    return ent, con


closed_all = read_lines(CLOSED_BOOK_PATH)

for variant in ["clean", "conflict"]:
    d = os.path.join(INPUTS, variant)
    questions = read_lines(os.path.join(d, "queries.txt"))
    test_lines = read_lines(os.path.join(d, "test.txt"))
    drafts = [clean(a) for a in read_lines(os.path.join(d, "output_force2.txt"))]
    with open(os.path.join(d, "index.json")) as f:
        closed = [clean(closed_all[x["popqa_index"]]) for x in json.load(f)]
    n = len(questions)
    claims = ['The answer to the question "%s" is %s.' % (q, a) for q, a in zip(questions, drafts)]

    premises, hyps = [], []
    for i in range(n):
        for line in test_lines[i * TOP_K:(i + 1) * TOP_K]:
            premises.append(line.split("[SEP]", 1)[1].strip())
            hyps.append(claims[i])
    ent, con = nli(premises, hyps)
    cb_ent, cb_con = nli(closed, claims)

    out = [{"draft": drafts[i], "closed_book": closed[i],
            "entail": ent[i * TOP_K:(i + 1) * TOP_K], "contra": con[i * TOP_K:(i + 1) * TOP_K],
            "cb_entail": cb_ent[i], "cb_contra": cb_con[i]} for i in range(n)]
    with open(os.path.join(d, "nli_draft.json"), "w") as f:
        json.dump(out, f)
    print("%s: %d questions. Example: draft=%r | closed-book=%r"
          % (variant, n, drafts[0], closed[0]))
