"""NLI signals for any answer file (e.g. the VERIFY second candidate).

Usage (run from baselines/CRAG on a GPU node):
    python ../../experiments/popqa_conflict/nli_answer_signal.py verify_alt.txt nli_alt.json
For each variant, reads crag_inputs/<variant>/<answers file> and writes
crag_inputs/<variant>/<output file> with P(entailment) and P(contradiction)
of the answer claim for each passage and for the closed-book answer.
"""
import json
import os
import re
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ANSWERS, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
MODEL = "/work/pi_ssahoo1_quinnipiac_edu/Tuana/models/nli_deberta_v3_large"
CLOSED_BOOK_PATH = "data/popqa/output/noret_selfrag7b.txt"
TOP_K, BATCH, MAX_WORDS = 10, 32, 40


def clean(text):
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
    lines = read_lines(os.path.join(d, "test.txt"))
    answers = [clean(a) for a in read_lines(os.path.join(d, ANSWERS))]
    with open(os.path.join(d, "index.json")) as f:
        closed = [clean(closed_all[x["popqa_index"]]) for x in json.load(f)]
    n = len(questions)
    claims = ['The answer to the question "%s" is %s.' % (q, a) for q, a in zip(questions, answers)]
    prem, hyp = [], []
    for i in range(n):
        for l in lines[i * TOP_K:(i + 1) * TOP_K]:
            prem.append(l.split("[SEP]", 1)[1].strip())
            hyp.append(claims[i])
    ent, con = nli(prem, hyp)
    cb_ent, cb_con = nli(closed, claims)
    out = [{"answer": answers[i], "entail": ent[i * TOP_K:(i + 1) * TOP_K],
            "contra": con[i * TOP_K:(i + 1) * TOP_K], "cb_entail": cb_ent[i],
            "cb_contra": cb_con[i]} for i in range(n)]
    with open(os.path.join(d, OUT), "w") as f:
        json.dump(out, f)
    print("%s: %d answers scored -> %s" % (variant, n, OUT))
