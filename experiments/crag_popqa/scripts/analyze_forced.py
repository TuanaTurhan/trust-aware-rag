"""Forced-action experiment and oracle analysis for CRAG on PopQA.

CRAG was run three extra times with --force_flag 0/1/2, so every question was
answered with the same action: 2 = internal (retrieved passages only),
1 = combined (passages + web), 0 = web only. This script compares the three
actions, rebuilds CRAG from them as a sanity check, computes the oracle
(best action per question), and measures how accuracy changes with the
thresholds.
"""
import json
import sys

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_PATTERN = "data/popqa/output/%s_selfrag7b.txt"
FLAGS_PATH = "data/popqa/output/craglog_selfrag7b.txt.flags.json"
UPPER_THRESHOLD = 0.592
LOWER_THRESHOLD = -0.995
ACTIONS = [2, 1, 0]
ACTION_NAMES = {2: "Correct(internal)", 1: "Ambiguous(combined)", 0: "Incorrect(web)"}

with open(GOLD_PATH) as f:
    gold_answers = [json.loads(line)["answers"] for line in f]
N = len(gold_answers)


def read_predictions(run_name):
    with open(OUTPUT_PATTERN % run_name) as f:
        return f.read().split("\n")


def correctness(predictions):
    """True/False per question, using the match metric."""
    return [bool(match(p, gold)) for p, gold in zip(predictions, gold_answers)]


# correct[a][i]: was question i answered correctly when action a was forced?
correct = {a: correctness(read_predictions("force%d" % a)) for a in ACTIONS}

with open(FLAGS_PATH) as f:
    saved = json.load(f)
crag_flags, scores, n_docs = saved["flags"], saved["scores"], saved["n_docs"]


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


def accuracy_of(actions):
    """Accuracy when question i is answered with action actions[i]."""
    return 100 * sum(correct[a][i] for i, a in enumerate(actions)) / N


print("=== 1) Same action for every question ===")
for a in ACTIONS:
    print("%-20s: %.2f%%" % (ACTION_NAMES[a], 100 * sum(correct[a]) / N))

print("\n=== 2) Sanity check ===")
print("CRAG (rebuilt from forced outputs): %.2f%%  (expected ~59.83)" % accuracy_of(crag_flags))

oracle = [any(correct[a][i] for a in ACTIONS) for i in range(N)]
print("\n=== 3) Oracle ===")
print("Best action for each question: %.2f%%" % (100 * sum(oracle) / N))
print("Questions that no action answers correctly:", sum(1 for x in oracle if not x))
for a in ACTIONS:
    only_this = sum(1 for i in range(N)
                    if correct[a][i] and not any(correct[b][i] for b in ACTIONS if b != a))
    print("Only %-20s correct: %d questions" % (ACTION_NAMES[a], only_this))
internal_not_web = sum(1 for i in range(N) if correct[2][i] and not correct[0][i])
web_not_internal = sum(1 for i in range(N) if correct[0][i] and not correct[2][i])
print("Internal correct, web wrong: %d | Web correct, internal wrong: %d"
      % (internal_not_web, web_not_internal))

print("\n=== 4a) Accuracy of each action within CRAG's decision groups ===")
for f in ACTIONS:
    idx = [i for i, x in enumerate(crag_flags) if x == f]
    row = " | ".join("%s %5.1f%%" % (ACTION_NAMES[a], 100 * sum(correct[a][i] for i in idx) / len(idx))
                     for a in ACTIONS)
    print("CRAG=%-20s (%4d questions): %s | oracle %5.1f%%"
          % (ACTION_NAMES[f], len(idx), row, 100 * sum(oracle[i] for i in idx) / len(idx)))

print("\n=== 4b) CRAG accuracy when the thresholds change ===")
for lower in [-0.98, -0.99, -0.995, -0.999, -1.001, -1.01, -1.02]:
    actions = decide_actions(UPPER_THRESHOLD, lower)
    print("upper %.3f  lower %7.3f | Incorrect %4d | accuracy %.2f%%"
          % (UPPER_THRESHOLD, lower, actions.count(0), accuracy_of(actions)))
for upper in [0.0, 0.5, 0.592, 0.7, 0.9]:
    actions = decide_actions(upper, LOWER_THRESHOLD)
    print("upper %5.3f  lower %7.3f | Correct %4d | accuracy %.2f%%"
          % (upper, LOWER_THRESHOLD, actions.count(2), accuracy_of(actions)))
