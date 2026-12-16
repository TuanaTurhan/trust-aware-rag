# Dynamic Trust-Aware Retrieval-Augmented Generation

Master's thesis research, Quinnipiac University. Work in progress.

A RAG system can retrieve passages that are on topic but wrong. This project studies when retrieved evidence should be used, verified, supplemented with a web search, or rejected, and compares the result with [CRAG](https://github.com/HuskyInSalt/CRAG).

## What is here

- **CRAG reproduction on PopQA:** 59.8% accuracy on 1,399 long-tail questions, the same as the paper.
- **PopQA-Conflict v1:** 748 PopQA questions in two versions, one with the original passages and one where supporting passages contain a false answer.
- **Decision policy:** uses natural language inference (NLI) to check a draft answer against the passages, then keeps the answer, switches to a second candidate, or searches the web.

## Results so far

5-fold cross-validation on PopQA-Conflict v1 (748 questions), Self-RAG LLaMA2-7B generator.

| | CRAG | Ours |
|---|---|---|
| Accuracy, original passages | 71.5% | 73.5% (p = 0.195) |
| Accuracy, corrupted passages | 38.2% | 41.7% (p = 0.027) |
| Answers that repeat the false answer (corrupted) | 32.1% | 27.4% |
| Web searches, both versions | 599 | 483 |

p-values are from McNemar's exact test against CRAG. The gain on the original passages is not statistically significant.

Source: `experiments/popqa_conflict/verify_cv_auto.txt`

## Limitations

- When the only supporting passage is corrupted, nothing in the retrieved text contradicts it. Accuracy on these questions is still low (36.7%, CRAG 33.6%).
- Always searching the web scores 57.6% on the corrupted version, because the web results were not corrupted. It also scores 57.6% on the original version, well below both systems.
- False answers are created by rule-based substitution, so some are easier to spot than real misinformation.

## Repository layout

- `experiments/crag_popqa/`: CRAG reproduction, forced-action runs, and uncertainty analysis. See its README for how to run.
- `experiments/popqa_conflict/`: dataset construction, NLI signals, decision policy, and results.

The SLURM files contain paths from our cluster. Change them before running.

## Credits

`experiments/crag_popqa/scripts/CRAG_Inference_fixed.py` is a modified copy of the inference script from [CRAG](https://github.com/HuskyInSalt/CRAG). The questions and passages come from [PopQA](https://huggingface.co/datasets/akariasai/PopQA).
