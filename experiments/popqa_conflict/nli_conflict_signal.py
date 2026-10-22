"""Conflict signal v1: answer-conditioned NLI over the retrieved passages.

For every question of PopQA-Conflict v1 and both variants (clean, conflict),
CRAG's answer is turned into a claim:
    The answer to the question "<question>" is <answer>.
An NLI model (premise = passage, hypothesis = claim) then gives
P(entailment) and P(contradiction) for each of the 10 passages.

Run from baselines/CRAG on a GPU node (see run_nli_signal.slurm):
    python ../../experiments/popqa_conflict/nli_conflict_signal.py
Writes crag_inputs/{clean,conflict}/nli_scores.json
"""
import json
import os
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "crag_inputs")
MODEL = "/work/pi_ssahoo1_quinnipiac_edu/Tuana/models/nli_deberta_v3_large"
TOP_K = 10
BATCH = 32
MAX_ANSWER_WORDS = 40


def clean_answer(text):
    """Remove Self-RAG reflection tokens (e.g. [Relevant]) and end tokens."""
    text = re.sub(r"\[[^\]]*\]", " ", text).replace("</s>", " ")
    return " ".join(text.split()[:MAX_ANSWER_WORDS])


def read_lines(path):
    with open(path) as f:
        return f.read().split("\n")


tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).half().cuda().eval()
ENTAIL = model.config.label2id["entailment"]
CONTRA = model.config.label2id["contradiction"]

for variant in ["clean", "conflict"]:
    d = os.path.join(INPUTS, variant)
    questions = read_lines(os.path.join(d, "queries.txt"))
    test_lines = read_lines(os.path.join(d, "test.txt"))
    answers = [clean_answer(a) for a in read_lines(os.path.join(d, "output_crag.txt"))]
    n = len(questions)
    assert len(test_lines) == n * TOP_K

    pairs = []  # (question index, passage text, claim)
    for i, q in enumerate(questions):
        claim = 'The answer to the question "%s" is %s.' % (q, answers[i])
        for line in test_lines[i * TOP_K:(i + 1) * TOP_K]:
            pairs.append((i, line.split("[SEP]", 1)[1].strip(), claim))

    entail, contra = [], []
    for start in range(0, len(pairs), BATCH):
        batch = pairs[start:start + BATCH]
        enc = tok([p for _, p, _ in batch], [h for _, _, h in batch], truncation="only_first",
                  max_length=512, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            probs = model(**enc).logits.float().softmax(-1).cpu()
        for (_, passage, _), pr in zip(batch, probs):
            empty = len(passage.split()) < 4
            entail.append(0.0 if empty else float(pr[ENTAIL]))
            contra.append(0.0 if empty else float(pr[CONTRA]))

    out = [{"answer": answers[i],
            "entail": entail[i * TOP_K:(i + 1) * TOP_K],
            "contra": contra[i * TOP_K:(i + 1) * TOP_K]} for i in range(n)]
    with open(os.path.join(d, "nli_scores.json"), "w") as f:
        json.dump(out, f)
    print("%s: %d questions, %d pairs. Example answers: %s"
          % (variant, n, len(pairs), [o["answer"] for o in out[:3]]))
