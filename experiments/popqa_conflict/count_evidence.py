"""Evidence inventory for building PopQA-Conflict.

For every PopQA question, counts how many of the top 10 retrieved passages
contain a gold answer. Questions with at least one supporting passage can
receive injected conflicts; questions with none are natural missing-evidence
cases, which are split further into SEARCH MORE and REJECT candidates.

Run from baselines/CRAG:
    python ../../experiments/popqa_conflict/count_evidence.py            # whole-word matching
    python ../../experiments/popqa_conflict/count_evidence.py substring  # original (over-counting) matching
"""
import json
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_PATTERN = "data/popqa/output/%s_selfrag7b.txt"
TOP_K = 10
MATCH_MODE = sys.argv[1] if len(sys.argv) > 1 else "word"   # "word" or "substring"

with open(GOLD_PATH) as f:
    data = [json.loads(line) for line in f]
N = len(data)


def read_predictions(run_name):
    with open(OUTPUT_PATTERN % run_name) as f:
        return f.read().split("\n")


def correctness(predictions):
    return np.array([bool(match(p, item["answers"])) for p, item in zip(predictions, data)])


web = correctness(read_predictions("force0"))
any_action = web | correctness(read_predictions("force1")) | correctness(read_predictions("force2conf"))
no_retrieval = correctness(read_predictions("noret"))


def contains_answer(text, answer):
    """Substring matching over-counts (e.g. "pol" inside "poland"), so the
    default is whole-word matching."""
    if MATCH_MODE == "substring":
        return answer in text
    return re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text) is not None


# For each question: in how many of the top passages does a gold answer appear?
n_supporting = []
for item in data:
    count = 0
    for passage in item["ctxs"][:TOP_K]:
        text = (passage.get("title", "") + " " + passage.get("text", "")).lower()
        if any(contains_answer(text, a.lower()) for a in item["answers"]):
            count += 1
    n_supporting.append(count)
n_supporting = np.array(n_supporting)

print("Answer matching:", MATCH_MODE)
print("=== 1) Is a gold answer in the top 10 passages? ===")
print("In at least 1 passage (conflict can be injected): %d (%.1f%%)"
      % ((n_supporting > 0).sum(), 100 * (n_supporting > 0).mean()))
print("In none (natural missing evidence)          : %d (%.1f%%)"
      % ((n_supporting == 0).sum(), 100 * (n_supporting == 0).mean()))

print("\n=== 2) Distribution of the number of passages containing the answer ===")
for k, n_questions in sorted(Counter(n_supporting.tolist()).items()):
    print("%2d passages: %4d questions" % (k, n_questions))
print("In at least 3 passages: %d | in at least 5 passages: %d"
      % ((n_supporting >= 3).sum(), (n_supporting >= 5).sum()))

missing = n_supporting == 0
print("\n=== 3) What happens on missing evidence questions? (%d questions) ===" % missing.sum())
print("Web search finds the answer (SEARCH MORE candidate): %d" % (missing & web).sum())
print("No action solves it                                : %d" % (missing & ~any_action).sum())
print("  ...and the model without retrieval does not know either (natural REJECT candidate): %d"
      % (missing & ~any_action & ~no_retrieval).sum())
