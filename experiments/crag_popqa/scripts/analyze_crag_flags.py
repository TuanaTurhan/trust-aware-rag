"""Analyze CRAG's retrieval decisions on PopQA.

Reads the evaluator scores and action flags saved by CRAG_Inference_fixed.py
and reports overall accuracy, accuracy per action, the T5 score distribution,
and how empty passages relate to the Incorrect action.
"""
import json
import statistics
import sys

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

OUTPUT_PATH = "data/popqa/output/craglog_selfrag7b.txt"
GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
UPPER_THRESHOLD = 0.592
LOWER_THRESHOLD = -0.995
EMPTY_SCORE = -1.0  # CRAG assigns -1.0 to empty passages without running T5
ACTION_NAMES = {2: "Correct", 1: "Ambiguous", 0: "Incorrect"}

with open(OUTPUT_PATH + ".flags.json") as f:
    saved = json.load(f)
scores, flags, n_docs = saved["scores"], saved["flags"], saved["n_docs"]

with open(OUTPUT_PATH) as f:
    predictions = f.read().split("\n")
with open(GOLD_PATH) as f:
    gold_answers = [json.loads(line)["answers"] for line in f]


def doc_scores(i):
    """Scores of the n_docs passages retrieved for question i."""
    return scores[i * n_docs:(i + 1) * n_docs]


print("=== Size check ===")
print("Questions:", len(flags), "| Scores:", len(scores),
      "| Predictions:", len(predictions), "| Gold answer lists:", len(gold_answers))

# A prediction is correct if it contains one of the gold answers
is_correct = [bool(match(p, gold)) for p, gold in zip(predictions, gold_answers)]
print("Overall accuracy: %.2f%%" % (100 * sum(is_correct) / len(is_correct)))

print("\n=== Action distribution and accuracy per action ===")
for action in [2, 1, 0]:
    idx = [i for i, a in enumerate(flags) if a == action]
    acc = 100 * sum(is_correct[i] for i in idx) / len(idx) if idx else 0
    print("%-10s: %5d questions (%5.1f%%) | accuracy: %5.1f%%"
          % (ACTION_NAMES[action], len(idx), 100 * len(idx) / len(flags), acc))

print("\n=== T5 evaluator scores ===")
empty = [s for s in scores if s == EMPTY_SCORE]
non_empty = [s for s in scores if s != EMPTY_SCORE]
print("Empty passages:", len(empty), "/", len(scores))
print("Scores (excluding empty): min %.3f | max %.3f | mean %.3f"
      % (min(non_empty), max(non_empty), statistics.mean(non_empty)))
print("Deciles (10%, 20% ... 90%):",
      [round(x, 3) for x in statistics.quantiles(non_empty, n=10)])
print("Above upper threshold (%.3f):" % UPPER_THRESHOLD,
      sum(1 for s in non_empty if s >= UPPER_THRESHOLD), "passages")
print("Below lower threshold (%.3f):" % LOWER_THRESHOLD,
      sum(1 for s in non_empty if s < LOWER_THRESHOLD), "passages (excluding empty)")

print("\n=== Empty passages and the Incorrect action ===")
all_empty = sum(1 for i in range(len(flags))
                if all(s == EMPTY_SCORE for s in doc_scores(i)))
print("Questions where all passages are empty:", all_empty)
incorrect = [i for i, a in enumerate(flags) if a == 0]
incorrect_with_empty = sum(1 for i in incorrect
                           if any(s == EMPTY_SCORE for s in doc_scores(i)))
print("Incorrect questions with at least one empty passage:",
      incorrect_with_empty, "/", len(incorrect))
