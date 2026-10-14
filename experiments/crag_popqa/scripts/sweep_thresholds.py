"""Threshold sensitivity of CRAG's action rule on PopQA.

Re-applies CRAG's decision rule to the saved T5 evaluator scores while
varying one threshold at a time, and reports how many questions fall into
each action (Correct / Ambiguous / Incorrect).
"""
import json

FLAGS_PATH = "data/popqa/output/craglog_selfrag7b.txt.flags.json"
DEFAULT_UPPER = 0.592
DEFAULT_LOWER = -0.995

with open(FLAGS_PATH) as f:
    saved = json.load(f)
scores, n_docs = saved["scores"], saved["n_docs"]


def decide_actions(upper, lower):
    """CRAG's rule: 2 = Correct, 1 = Ambiguous, 0 = Incorrect."""
    actions = []
    for start in range(0, len(scores), n_docs):
        doc_scores = scores[start:start + n_docs]
        if any(s >= upper for s in doc_scores):
            actions.append(2)
        elif any(s >= lower for s in doc_scores):
            actions.append(1)
        else:
            actions.append(0)
    return actions


def report(upper, lower):
    actions = decide_actions(upper, lower)
    print("upper %6.3f  lower %7.3f | Correct %4d | Ambiguous %4d | Incorrect %4d"
          % (upper, lower, actions.count(2), actions.count(1), actions.count(0)))


print("=== Varying the lower threshold (upper fixed at %.3f) ===" % DEFAULT_UPPER)
for lower in [-0.98, -0.99, -0.993, -0.995, -0.997, -0.999, -1.001, -1.005, -1.01, -1.02]:
    report(DEFAULT_UPPER, lower)

print("\n=== Varying the upper threshold (lower fixed at %.3f) ===" % DEFAULT_LOWER)
for upper in [0.0, 0.3, 0.5, 0.592, 0.7, 0.8, 0.9]:
    report(upper, DEFAULT_LOWER)
