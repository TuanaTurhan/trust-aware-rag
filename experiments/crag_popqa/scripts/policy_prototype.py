"""Prototype of a learned action-selection policy (relevance features only).

For each question we know, from the forced-action runs, whether each action
would have answered correctly. A classifier per action predicts
P(correct | action, features) from features that are available BEFORE any
action is taken, and the policy picks the action with the highest predicted
probability. Accuracy is measured with 5-fold cross-validation over 5 seeds
and compared with CRAG and the oracle.
"""
import json
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts")
from metrics import match  # same metric as CRAG's eval.py --metric match

GOLD_PATH = "retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl"
OUTPUT_PATTERN = "data/popqa/output/%s_selfrag7b.txt"
FLAGS_PATH = "data/popqa/output/craglog_selfrag7b.txt.flags.json"
INTERNAL_KNOWLEDGE_PATH = "data/popqa/ref/correct"  # CRAG's refined passages
UPPER_THRESHOLD = 0.592
LOWER_THRESHOLD = -0.995
EMPTY_SCORE = -1.0
N_FOLDS = 5
N_SEEDS = 5

# Action codes follow CRAG: 0 = web, 1 = combined, 2 = internal
WEB, COMBINED, INTERNAL = 0, 1, 2

# --- Data: gold answers and the outcome of every forced action ---
with open(GOLD_PATH) as f:
    gold_answers = [json.loads(line)["answers"] for line in f]
N = len(gold_answers)


def read_predictions(run_name):
    with open(OUTPUT_PATTERN % run_name) as f:
        return f.read().split("\n")


def correctness(predictions):
    return [bool(match(p, gold)) for p, gold in zip(predictions, gold_answers)]


# Y[i, a] = 1 if action a answered question i correctly
Y = np.stack([np.array(correctness(read_predictions("force%d" % a)))
              for a in [WEB, COMBINED, INTERNAL]], axis=1).astype(int)

# --- CRAG's saved evaluator scores and decisions ---
with open(FLAGS_PATH) as f:
    saved = json.load(f)
n_docs = saved["n_docs"]
scores = np.array(saved["scores"]).reshape(N, n_docs)
crag_actions = np.array(saved["flags"])
with open(INTERNAL_KNOWLEDGE_PATH) as f:
    internal_knowledge = [line.strip() for line in f]
assert len(internal_knowledge) == N


# --- Features: only information available BEFORE an action is taken ---
def relevance_features(doc_scores, knowledge):
    non_empty = doc_scores[doc_scores != EMPTY_SCORE]
    ranked = np.sort(doc_scores)[::-1]
    return [
        ranked[0],                                  # top score
        ranked[1],                                  # second score
        ranked[0] - ranked[1],                      # gap between top two
        doc_scores.mean(),                          # mean score
        (doc_scores >= UPPER_THRESHOLD).sum(),      # passages above upper threshold
        (doc_scores >= 0).sum(),                    # passages above zero
        (doc_scores >= LOWER_THRESHOLD).sum(),      # passages above lower threshold
        (doc_scores == EMPTY_SCORE).sum(),          # empty passages
        non_empty.std() if len(non_empty) > 1 else 0.0,  # spread of scores
        len(knowledge.split()),                     # length of refined knowledge
    ]


X = np.array([relevance_features(scores[i], internal_knowledge[i]) for i in range(N)],
             dtype=float)


def web_searches(actions):
    """Number of questions whose action uses web search (web or combined)."""
    return int(((actions == WEB) | (actions == COMBINED)).sum())


# --- Reference points ---
print("=== Reference points ===")
print("Always combined         : %.2f%% | web searches: %d questions"
      % (100 * Y[:, COMBINED].mean(), N))
print("CRAG (2 fixed thresholds): %.2f%% | web searches: %d questions"
      % (100 * Y[np.arange(N), crag_actions].mean(), web_searches(crag_actions)))
print("Oracle (upper bound)    : %.2f%%" % (100 * Y.max(axis=1).mean()))


# --- Learned policy: predict P(correct) for each action, pick the highest ---
def learned_policy(make_model, seed):
    predicted = np.zeros((N, 3))
    folds = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(X):
        for a in range(3):
            model = make_model()
            model.fit(X[train_idx], Y[train_idx, a])
            predicted[test_idx, a] = model.predict_proba(X[test_idx])[:, 1]
    chosen = predicted.argmax(axis=1)
    return 100 * Y[np.arange(N), chosen].mean(), chosen


models = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(),
                                                 LogisticRegression(max_iter=1000)),
    "Gradient boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                            random_state=0),
}

print("\n=== Learned policy (5-fold cross validation, 5 different splits) ===")
for name, make_model in models.items():
    results = [learned_policy(make_model, seed) for seed in range(N_SEEDS)]
    accuracies = [acc for acc, _ in results]
    chosen = results[0][1]
    print("%-20s: %.2f%% +- %.2f | choices (first split): internal %d, combined %d, web %d"
          " | web searches: %d questions"
          % (name, np.mean(accuracies), np.std(accuracies),
             (chosen == INTERNAL).sum(), (chosen == COMBINED).sum(), (chosen == WEB).sum(),
             web_searches(chosen)))
