# CRAG on PopQA: reproduction and analysis

Original code: https://github.com/HuskyInSalt/CRAG (cloned to baselines/CRAG, not tracked here).
Generator: selfrag/selfrag_llama2_7b. Evaluator: CRAG T5-large (authors' release).
Data: PopQA long-tail (1,399 q.); verification details in ../../NOTES.md.

## Results (eval.py --metric match)
| Method                         | Ours  | Paper |
|--------------------------------|-------|-------|
| no_retrieval                   | 27.9  | -     |
| rag                            | 52.8  | 52.8  |
| crag                           | 59.8  | 59.8  |
| always internal / combined / web | 56.75 / 58.18 / 48.46 | - |
| oracle (best action per question) | 66.76 | - |

## Files
- scripts/CRAG_Inference_fixed.py: copy of scripts/CRAG_Inference.py with:
  1. no_retrieval prompt fix (original crashes on PopQA: paragraph=None);
  2. saves evaluator scores + flags to <output>.flags.json;
  3. --force_flag {0,1,2} forces web / combined / internal knowledge for all questions;
  4. saves generator log-probs to <output>.conf.json.
  None of these change CRAG's own results (59.83 reproduced).
- scripts/analyze_crag_flags.py: action distribution and per-action accuracy.
- scripts/sweep_thresholds.py: threshold sensitivity of CRAG's routing.
- scripts/analyze_forced.py: forced-action experiment, oracle, accuracy vs thresholds.
- scripts/policy_prototype.py: learned policy on relevance-only features (ablation row 1).
- slurm/: Unity job files. outputs/: predictions and saved scores.

## How to run
Copy scripts/CRAG_Inference_fixed.py into baselines/CRAG/scripts/ and the other
scripts/slurm files into baselines/CRAG/, then run from baselines/CRAG/.

CRAG itself is not included in this repository. Get it with
`git clone https://github.com/HuskyInSalt/CRAG baselines/CRAG` and follow its README
for the models and the PopQA data. The PopQA-Conflict scripts are also run from
baselines/CRAG, e.g. `python ../../experiments/popqa_conflict/count_evidence.py`.
