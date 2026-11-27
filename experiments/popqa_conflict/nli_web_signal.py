"""NLI signals for the web answer (input for REJECT).

For each variant, checks whether the web passages (CRAG's 'incorrect'
knowledge, passages separated by ' ; ') support or contradict the web
answer (output_force0.txt). Same NLI model and claim template as
nli_answer_signal.py. Writes crag_inputs/<variant>/nli_web.json.
Run from baselines/CRAG on a GPU node.
"""
import json
import os
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
MODEL = "/work/pi_ssahoo1_quinnipiac_edu/Tuana/models/nli_deberta_v3_large"
BATCH, MAX_WORDS = 32, 40


def clean_answer(text):
    text = re.sub(r"\[[^\]]*\]", " ", text).replace("</s>", " ")
    return " ".join(text.split()[:MAX_WORDS])


def web_passages(line):
    line = re.sub(r"\[\d+\]", "", line.lstrip("#"))
    return [p.strip() for p in line.split(" ; ") if p.strip()]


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


for variant in ["clean", "conflict"]:
    d = os.path.join(INPUTS, variant)
    questions = read_lines(os.path.join(d, "queries.txt"))
    n = len(questions)
    answers = [clean_answer(a) for a in read_lines(os.path.join(d, "output_force0.txt"))[:n]]
    webs = [web_passages(l) for l in read_lines(os.path.join(d, "incorrect"))[:n]]
    claims = ['The answer to the question "%s" is %s.' % (q, a) for q, a in zip(questions, answers)]
    prem, hyp, owner = [], [], []
    for i in range(n):
        for p in webs[i]:
            prem.append(p)
            hyp.append(claims[i])
            owner.append(i)
    ent, con = nli(prem, hyp)
    out = [{"answer": answers[i], "entail": [], "contra": []} for i in range(n)]
    for i, e, c in zip(owner, ent, con):
        out[i]["entail"].append(e)
        out[i]["contra"].append(c)
    with open(os.path.join(d, "nli_web.json"), "w") as f:
        json.dump(out, f)
    n_pass = sum(len(w) for w in webs)
    print("%s: %d answers, %d web passages scored -> nli_web.json" % (variant, n, n_pass))
