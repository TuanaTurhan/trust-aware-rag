"""Combining relevance and uncertainty for action selection on PopQA.

  0) reference numbers (CRAG and oracle),
  1) whether the two signals are complementary: their rank correlation and
     how well each feature set predicts a correct internal answer (CV AUROC),
  2) a learned policy (argmax of predicted P(correct) per action) for each
     feature set, with a bootstrap 95% CI of the difference to CRAG,
  3) an uncertainty cascade whose threshold is chosen on the training folds
     only, so the reported accuracy is not tuned on the test questions.
"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_PATTERN = "data/popqa/output/%s_selfrag7b.txt"
FLAGS_PATH = "data/popqa/output/craglog_selfrag7b.txt.flags.json"
CONFIDENCE_PATH = "data/popqa/output/force2conf_selfrag7b.txt.conf.json"
INTERNAL_KNOWLEDGE_PATH = "data/popqa/ref/correct"  # CRAG's refined passages
UPPER_THRESHOLD = 0.592
LOWER_THRESHOLD = -0.995
EMPTY_SCORE = -1.0
N_FOLDS = 5
N_SEEDS = 5
N_BOOTSTRAP = 2000
INTERNAL = 2  # CRAG action codes: 0 = web, 1 = combined, 2 = internal

# --- Outcomes of every forced action ---
with open(GOLD_PATH) as f:
    gold_answers = [json.loads(line)["answers"] for line in f]
N = len(gold_answers)


def read_predictions(run_name):
    with open(OUTPUT_PATTERN % run_name) as f:
        return f.read().split("\n")


def correctness(predictions):
    """1 if the prediction contains a gold answer, else 0."""
    return np.array([bool(match(p, gold)) for p, gold in zip(predictions, gold_answers)]).astype(int)


internal = correctness(read_predictions("force2conf"))
combined = correctness(read_predictions("force1"))
web = correctness(read_predictions("force0"))
Y = np.stack([web, combined, internal], axis=1)   # column index = CRAG action code

# --- CRAG decisions, relevance scores, refined knowledge, confidence ---
with open(FLAGS_PATH) as f:
    saved = json.load(f)
crag_actions = np.array(saved["flags"])
crag_correct = Y[np.arange(N), crag_actions]
scores = np.array(saved["scores"]).reshape(N, saved["n_docs"])
with open(INTERNAL_KNOWLEDGE_PATH) as f:
    internal_knowledge = [line.strip() for line in f]
with open(CONFIDENCE_PATH) as f:
    confidence = json.load(f)
total_logprob = np.array([c["cum_logprob"] for c in confidence])
n_tokens = np.array([max(c["n_tokens"], 1) for c in confidence])
mean_logprob = total_logprob / n_tokens            # length-normalised confidence


def relevance_features(doc_scores, knowledge):
    """Same 10 relevance features as policy_prototype.py."""
    non_empty = doc_scores[doc_scores != EMPTY_SCORE]
    ranked = np.sort(doc_scores)[::-1]
    return [ranked[0], ranked[1], ranked[0] - ranked[1], doc_scores.mean(),
            (doc_scores >= UPPER_THRESHOLD).sum(), (doc_scores >= 0).sum(),
            (doc_scores >= LOWER_THRESHOLD).sum(), (doc_scores == EMPTY_SCORE).sum(),
            non_empty.std() if len(non_empty) > 1 else 0.0,
            len(knowledge.split())]


RELEVANCE = np.array([relevance_features(scores[i], internal_knowledge[i]) for i in range(N)],
                     dtype=float)
UNCERTAINTY = np.stack([mean_logprob, total_logprob, n_tokens], axis=1).astype(float)
FEATURE_SETS = {
    "relevance only": RELEVANCE,
    "uncertainty only": UNCERTAINTY,
    "relevance + uncertainty": np.hstack([RELEVANCE, UNCERTAINTY]),
}


def logistic_regression():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def gradient_boosting():
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)


def bootstrap_ci(a, b, n_resamples=N_BOOTSTRAP):
    """95% CI of the accuracy difference (a - b) in points, paired resampling."""
    idx = np.random.default_rng(0).integers(0, N, (n_resamples, N))
    diffs = 100 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
    return np.percentile(diffs, [2.5, 97.5])


def web_searches(actions):
    """Questions whose action uses web search (anything except internal)."""
    return int((actions != INTERNAL).sum())


print("=== 0) Reference ===")
print("CRAG %.2f%% | web searches: %d | oracle %.2f%%"
      % (100 * crag_correct.mean(), web_searches(crag_actions), 100 * Y.max(axis=1).mean()))

print("\n=== 1) Do the signals complement each other? (is the internal answer correct, CV AUROC) ===")
print("Spearman correlation (T5 top score vs. uncertainty): %.3f"
      % spearmanr(scores.max(axis=1), mean_logprob).correlation)
for name, X in FEATURE_SETS.items():
    folds = KFold(N_FOLDS, shuffle=True, random_state=0)
    p = cross_val_predict(logistic_regression(), X, internal, cv=folds,
                          method="predict_proba")[:, 1]
    print("%-26s: AUROC %.3f" % (name, roc_auc_score(internal, p)))


print("\n=== 2) Learned policy (argmax P(correct), 5-fold x 5 seeds) ===")


def learned_policy(X, make_model, seed):
    predicted = np.zeros((N, 3))
    for train_idx, test_idx in KFold(N_FOLDS, shuffle=True, random_state=seed).split(X):
        for a in range(3):
            model = make_model()
            model.fit(X[train_idx], Y[train_idx, a])
            predicted[test_idx, a] = model.predict_proba(X[test_idx])[:, 1]
    return predicted.argmax(axis=1)


for name, X in FEATURE_SETS.items():
    for model_name, make_model in [("LR", logistic_regression), ("GB", gradient_boosting)]:
        choices = [learned_policy(X, make_model, seed) for seed in range(N_SEEDS)]
        accuracies = [100 * Y[np.arange(N), c].mean() for c in choices]
        lo, hi = bootstrap_ci(Y[np.arange(N), choices[0]], crag_correct)
        print("%-26s %s: %.2f%% +- %.2f | web searches: %4d | difference to CRAG, 95%% CI: [%+.2f, %+.2f]"
              % (name, model_name, np.mean(accuracies), np.std(accuracies),
                 web_searches(choices[0]), lo, hi))


print("\n=== 3) Cascade policy, threshold chosen by CV (best threshold on the training folds) ===")


def cascade(fallback, seed):
    """Keep the internal answer if confident enough, otherwise use the fallback.

    For each fold, the confidence threshold (a percentile in steps of 5) is the
    one with the best accuracy on the training part; it is then applied to the
    test part.
    """
    outcome = np.zeros(N, int)
    n_web = 0
    for train_idx, test_idx in KFold(N_FOLDS, shuffle=True, random_state=seed).split(mean_logprob):
        best = None  # (training accuracy, threshold)
        for q in range(0, 101, 5):
            t = np.percentile(mean_logprob[train_idx], q) if q < 100 else np.inf
            acc = np.where(mean_logprob[train_idx] >= t,
                           internal[train_idx], fallback[train_idx]).mean()
            if best is None or acc > best[0]:
                best = (acc, t)
        confident = mean_logprob[test_idx] >= best[1]
        outcome[test_idx] = np.where(confident, internal[test_idx], fallback[test_idx])
        n_web += int((~confident).sum())
    return outcome, n_web


for fallback_name, fallback in [("combined", combined), ("web", web)]:
    results = [cascade(fallback, seed) for seed in range(N_SEEDS)]
    accuracies = [100 * outcome.mean() for outcome, _ in results]
    searches = [n_web for _, n_web in results]
    lo, hi = bootstrap_ci(results[0][0], crag_correct)
    print("Uncertainty -> %-8s: %.2f%% +- %.2f | web searches: %.0f +- %.0f | difference to CRAG, 95%% CI: [%+.2f, %+.2f]"
          % (fallback_name, np.mean(accuracies), np.std(accuracies),
             np.mean(searches), np.std(searches), lo, hi))
