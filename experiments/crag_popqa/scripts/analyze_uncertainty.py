"""Uncertainty signal: does the generator's own confidence predict correctness?

The internal-only run was repeated with token log-probabilities saved
(force2conf, see CRAG_Inference_fixed.py). This script
  1) checks the repeated run against the original one,
  2) measures how well confidence predicts a correct internal answer (AUROC),
     compared with the T5 relevance score,
  3) evaluates a cascade policy: keep the internal answer when confidence is
     high enough, otherwise fall back to the combined or web action.
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_PATTERN = "data/popqa/output/%s_selfrag7b.txt"
FLAGS_PATH = "data/popqa/output/craglog_selfrag7b.txt.flags.json"
CONFIDENCE_PATH = "data/popqa/output/force2conf_selfrag7b.txt.conf.json"
INTERNAL = 2

with open(GOLD_PATH) as f:
    gold_answers = [json.loads(line)["answers"] for line in f]
N = len(gold_answers)


def read_predictions(run_name):
    with open(OUTPUT_PATTERN % run_name) as f:
        return f.read().split("\n")


def correctness(predictions):
    """1 if the prediction contains a gold answer, else 0."""
    return np.array([bool(match(p, gold)) for p, gold in zip(predictions, gold_answers)]).astype(int)


internal = correctness(read_predictions("force2conf"))      # repeated run, with confidence
internal_old = correctness(read_predictions("force2"))      # original internal-only run
combined = correctness(read_predictions("force1"))
web = correctness(read_predictions("force0"))

with open(FLAGS_PATH) as f:
    saved = json.load(f)
crag_actions = np.array(saved["flags"])
Y = np.stack([web, combined, internal], axis=1)   # column index = CRAG action code
crag_accuracy = 100 * Y[np.arange(N), crag_actions].mean()
crag_web_searches = int((crag_actions != INTERNAL).sum())

print("=== 1) Sanity check ===")
print("Internal accuracy: new %.2f%% | old %.2f%% | questions with a different result: %d"
      % (100 * internal.mean(), 100 * internal_old.mean(), int((internal != internal_old).sum())))

# --- Confidence of the internal answer ---
with open(CONFIDENCE_PATH) as f:
    confidence = json.load(f)
total_logprob = np.array([c["cum_logprob"] for c in confidence])
n_tokens = np.array([max(c["n_tokens"], 1) for c in confidence])
mean_logprob = total_logprob / n_tokens            # length-normalised confidence
scores = np.array(saved["scores"]).reshape(N, saved["n_docs"])
t5_top = scores.max(axis=1)

print("\n=== 2) Signal quality: is the answer from internal knowledge correct? (AUROC) ===")
print("T5 relevance (top score)             : %.3f" % roc_auc_score(internal, t5_top))
print("Uncertainty (total log-probability)  : %.3f" % roc_auc_score(internal, total_logprob))
print("Uncertainty (mean per token)         : %.3f" % roc_auc_score(internal, mean_logprob))

print("\n=== 3) Cascade policy: internal if confidence >= threshold, otherwise fallback action ===")
print("Reference: CRAG %.2f%% | web searches: %d questions" % (crag_accuracy, crag_web_searches))
for fallback_name, fallback in [("combined", combined), ("web", web)]:
    print("\n-- Fallback action: %s --" % fallback_name)
    for percent in [0, 10, 20, 30, 40, 50, 60, 70, 80, 100]:
        # the least confident `percent`% of questions go to the fallback action
        threshold = np.percentile(mean_logprob, percent) if percent < 100 else np.inf
        confident = mean_logprob >= threshold
        outcome = np.where(confident, internal, fallback)
        print("Questions sent to fallback %3d%% | web searches: %4d questions | accuracy %.2f%%"
              % (percent, int((~confident).sum()), 100 * outcome.mean()))
