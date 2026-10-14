# Research Notes — Dynamic Trust-Aware RAG

## 2026-10-02 — PopQA data
- The original Self-RAG eval_data Google Drive link has been removed ("file does not exist").
- Replacement: HuggingFace mirror awinml/popqa_longtail (1,399 questions).
- Verification 1: identical to CRAG's data/popqa/sources (1399/1399 questions, same order).
- Verification 2: identical to official akariasai/PopQA (1399/1399 answer lists match; all pop < 100).
- Location: baselines/CRAG/retrieval_lm/eval_data/popqa_longtail_w_gs.jsonl
- CRAG ships precomputed PopQA knowledge: data/popqa/ref/{correct,incorrect,ambiguous}
  (incorrect = the authors' 2024 web search results) -> no OpenAI/serper needed for PopQA.
- Models: models/crag_evaluator (T5-large, from authors' Google Drive),
          models/selfrag_llama2_7b (HuggingFace selfrag/selfrag_llama2_7b).

## 2026-10-02 — CRAG reproduction on PopQA
- Job 65165901, partition gpu-preempt, node gpu014, 1x NVIDIA A100-SXM4-80GB.
- Generator: selfrag_llama2_7b (fp16 via vLLM 0.2.5). Evaluator: CRAG T5-large.
- Settings: --method crag --ndocs 10 --batch_size 8 --upper_threshold 0.592 --lower_threshold 0.995 (negated in code).
- Runtime: model load ~1 min, evaluator scoring ~11 min, generation 5 min 10 s (1399 questions, sent one by one).
- Output: data/popqa/output/crag_selfrag7b.txt
- Result (eval.py --metric match): 0.5983 -> 59.8%. Paper (Table 1, SelfRAG-LLaMA2-7b): 59.8. Exact reproduction.

## 2026-10-08 — Baseline runs: two issues fixed
- GPU: rag job landed on gpu058 (very new RTX 6000 slice) -> "no kernel image is available".
  torch 2.1.2 (cu121) has no kernels for that architecture. sm_XX tags are a lower bound only,
  so constraint changed to an explicit list: --constraint="a100|h100|a40|l40s|rtx8000".
- Bug in original CRAG code: --method no_retrieval crashes for PopQA, because format_prompt
  always concatenates the paragraph (None) into the prompt (likely introduced in the 2024-10-08
  prompt update; the old commented-out format had an "if paragraph is not None" check).
- Fix in scripts/CRAG_Inference_fixed.py (original file untouched):
  1) If paragraph is None, PopQA prompt = same template without the "Documents" part:
     "Follow the instruction and answer the question.\n\nInstruction: Answer the question: <q>"
     (only difference from rag/crag prompt = no documents).
  2) CRAG mode saves evaluator scores + per-question flags to <output_file>.flags.json.
- Empty passages: lines ending with [SEP] get score -1.0 without running T5 -> labeled '0'.
- QOS short (max 4 h, priority +10) allows only one submitted job per user at a time.

## 2026-10-08 — CRAG action analysis on PopQA (craglog run, flags saved)
- craglog accuracy = 59.83 (identical to crag) -> logging does not change behavior.
- Action distribution: Correct 754 (53.9%), Ambiguous 426 (30.5%), Incorrect 219 (15.7%).
  (My earlier guess that Ambiguous dominates was wrong.)
- Per-action accuracy (own match, ~0.6 pt above eval.py; to be aligned):
  Correct 78.1%, Ambiguous 36.4%, Incorrect 46.6%. Ambiguous (fused) is the worst.
  Caveat: selection effect (Ambiguous questions may be harder) -> needs forced-action experiment.
- T5 scores: range [-1.063, 1.095], strongly bimodal; ~70% of docs in [-1.04, -0.999].
  Lower threshold -0.995 sits inside the dense mass -> likely very threshold-sensitive.
- Empty passages: 1321/13990 (9.4%), scored -1.0 without T5. 142/219 Incorrect questions
  have >=1 empty passage. CRAG does not distinguish "bad evidence" from "missing evidence".
- Next: align accuracy with eval.py; threshold sensitivity sweep; forced-action experiment
  (all-internal / all-external / all-combined) -> oracle upper bound for action selection.

## 2026-10-08 — Threshold sensitivity (from saved CRAG scores, no GPU)
- Per-action accuracy with eval.py's match (case-sensitive substring): overall 59.83;
  Correct 78.0%, Ambiguous 35.2%, Incorrect 45.2%.
- Lower threshold is knife-edge: -0.999 -> 153 Incorrect, -1.001 -> 28 Incorrect
  (0.002 change moves 125 questions = 9% of PopQA). Over [-0.98, -1.02]: Incorrect 309 -> 0.
- Paper appendix says -0.99, code uses -0.995: this rounding alone = 36 questions (255 vs 219).
- Upper threshold is stable: 0.0 -> 0.9 changes Correct only 777 -> 646.
- Reason: positive scores are well separated (~+1); negative scores form a dense cluster
  around -1, and the lower threshold sits inside it.
- Forced-action jobs submitted: force0 (all web), force1 (all combined), force2 (all internal).

## 2026-10-08 — Forced-action experiment (PopQA, SelfRAG-LLaMA2-7B, eval.py match)
- Same action for all questions: internal(Correct) 56.75 | combined(Ambiguous) 58.18 | web(Incorrect) 48.46.
  CRAG 59.83 -> only +1.6 over "always combined".
- Rebuilt CRAG from forced outputs: 59.76 (1-question GPU nondeterminism) -> experiment valid.
- Oracle (best action per question): 66.76 -> +7.0 headroom over CRAG.
  465/1399 (33%) unsolvable by any action. Unique wins: internal 53, combined 17, web 46.
  Internal right & web wrong: 239; web right & internal wrong: 123.
- Within CRAG groups (internal / combined / web / oracle):
  Correct(754):   77.9 / 75.3 / 58.5 / 83.8
  Ambiguous(426): 32.4 / 35.2 / 32.4 / 44.4
  Incorrect(219): 31.5 / 43.8 / 45.2 / 51.6
  -> CRAG picks the best FIXED action in every group.
  -> CORRECTION: low Ambiguous accuracy is a selection effect, NOT harm from fusion.
- Threshold sweep with accuracy: lower thr -0.98..-1.02 -> 59.47..59.76; upper 0.0..0.9 -> 59.47..59.90.
  -> CORRECTION: routing is fragile but accuracy is insensitive (boundary actions perform similarly).
- Thesis framing: do NOT claim "fusion hurts" or "thresholds hurt accuracy" on PopQA.
  Claim: a single relevance score cannot predict per-question which knowledge source helps;
  oracle gap = 7 points is the measurable target for a failure-type-aware policy.

## 2026-10-08 — Decision rule (core of the Method section)
Existing systems: one score + fixed thresholds, no action costs
  (CRAG: max T5 relevance, 0.592 / -0.995; EvidentialRAG: U_global, 0.35 / 0.65;
   ConflictRAG: conflict prob > 0.7; Evaluation Agent: Trust Index > 0.5).

Ours: expected-utility decision over signals s = (r, sigma, kappa, u)
  = (relevance, sufficiency, conflict, uncertainty)
  U(a | s) = P(correct | a, s) - rho * P(wrong | a, s) - lambda * c(a)
  a* = argmax_{a in {USE, VERIFY, SEARCH MORE, REJECT}} U(a | s),  U(REJECT) = 0
  P(correct | a, s) = sigmoid(w_a . s + b_a)   (logistic regression per action; interpretable weights)
  rho    = penalty for a wrong answer (risk level of the domain)
  c(a)   = measured cost of action a (latency / LLM calls / searches)
  lambda = weight on cost
- CRAG is a special case: s = (r) only, rho = lambda = 0, P approximated by two thresholds.
- Hypothesis in this language: w_VERIFY on conflict > 0, w_SEARCH on (missing) sufficiency > 0.
- Plan: (1) estimate with relevance-only features (ablation row 1);
        (2) add cost term -> accuracy-cost curve;
        (3) add real sufficiency / conflict signals and measure the gain toward the oracle (66.8).

## 2026-10-08 — Ablation row 1: relevance-only learned policy (negative result)
- Features: 10 relevance-derived features (top-1/top-2 score, gap, mean, counts above thresholds,
  #empty, std, internal-knowledge length). No web-derived features (avoid leakage).
- 5-fold CV x 5 seeds, argmax of per-action P(correct):
  Logistic regression 58.47 +- 0.30 (web on 760 q) | Gradient boosting 58.91 +- 0.42 (web on 798 q)
  vs CRAG 59.76 (web on 645 q), always-combined 58.18, oracle 66.76.
- Conclusion: relevance alone, thresholded or learned, closes none of the 7-point oracle gap.
  Per-action models mostly learn question difficulty, not which action is better
  (actions disagree on few questions: internal>web 239, web>internal 123).
- Next: uncertainty signal = generator confidence (token log-probs) for the answer
  produced with internal knowledge (available before any web search; cheap).

## 2026-10-08 — Uncertainty signal (generator confidence with internal knowledge)
- force2conf run: internal accuracy 56.83 (old 56.75, 1 question differs) -> logprobs do not change answers.
- Signal = mean token log-prob of the answer generated with internal knowledge (pre-search, cheap).
- Predicting "internal answer correct" (5-fold CV AUROC):
  relevance (10 feats) 0.797 | uncertainty 0.759 | both 0.837. Spearman(T5 max, uncertainty) = 0.38
  -> complementary signals.
- Learned policy (argmax P(correct), LR, 5-fold x 5 seeds; 95% bootstrap CI of diff vs CRAG):
  relevance-only 58.41 (web 753) [-2.50,-0.36] (significantly worse)
  uncertainty-only 59.77 (web 656) [-1.50,+1.22]
  relevance+uncertainty 60.41 (web 660) [-0.86,+1.57] (comparable; +2.0 over relevance-only)
- Cascade (internal answer if confident, else web; threshold chosen by CV on train folds):
  59.89 +- 0.18 with 345 +- 11 web searches vs CRAG 59.83 with 645 -> same accuracy, -47% web searches.
  Trade-off: LLM generations 1399 -> 1744 (+25%). Cost must be decomposed (searches, LLM calls, latency).
- Oracle 66.76 still far: need conflict / sufficiency signals and PopQA-Conflict data.

## 2026-10-08 — PopQA-Conflict design (draft, to discuss with professor)
Professor approved: build own conflict data from PopQA. Decisions so far:
- Conflict generation: rule-based entity substitution (gold answer -> same-relation answer
  from another PopQA question). Controlled, free, reproducible. LLM-written counterfactuals later.
- SEARCH MORE fairness: two settings, "clean search" vs "poisoned search".
- Metric: correct / misled (outputs the injected fake answer) / other wrong / abstain.
- REJECT data needed: natural unanswerable + synthetic fictitious-entity questions.
Evidence counts (gold answer in top-10 passages, case-insensitive substring):
- present in >=1 passage: 1034 (73.9%); absent: 365 (26.1%)
- #answer passages: 1:344, 2:128, 3:98, 4:74, 5:68, 6:63, 7:47, 8:53, 9:58, 10:101
  -> conflict levels must be ratios (minority / balanced / majority false), not fixed counts.
- NEW: "silent misinformation" = only 1 answer passage, corrupted -> no visible conflict.
  VERIFY cannot detect it; only SEARCH MORE can. Visible conflict -> VERIFY.
- Absent (365): web solves 61; no action solves 279; 275 also unknown without docs
  -> natural REJECT candidates (noisy: match metric is strict) -> add synthetic fake-entity set.

## 2026-10-09 — Conflict pilot (15 questions) and corrected evidence counts
- BUG in earlier count: substring matching let short aliases ("pol", "polit.") match inside
  "Poland", "police" -> overcount. Fixed with whole-word regex.
- Corrected counts (gold in top-10, whole word): present 996 | absent 403 | exactly 1 (silent) 387 |
  >=2 (visible conflict) 609. 358 questions changed.
- Pilot (seed 0): 10 visible (corrupt half of answer passages) + 5 silent (corrupt the only one).
  8/15 corruptions not clean (gold still in title/text). Observations:
  * answer string != supporting passage (John Blake Jr.: passage is about a different person;
    gold only in a disambiguation note) -> require passage title to match s_wiki_title.
  * residual cues remain (football->canoeing but "goalkeeping" stays; Turkey->Sri Lanka with
    Turkish place names) -> conflicts may be easy to spot; limitation of rule-based substitution;
    motivates LLM-written counterfactuals as a second test set.
- Files: baselines/CRAG/build_conflict_sample.py, conflict_sample.{json,txt}
- Unclean-corruption diagnosis: all 8 cases have gold removed from text; gold remains only in TITLE.
  (a) answer inside the question (Fussball-Bundesliga -> football; Camogie -> camogie): exclude
      questions whose gold answer appears in the question (answer leakage).
  (b) passage about the answer entity (title "Scott Bradley (composer)"): substitute in title too,
      or skip such passages.

## Oct 14 - Code cleanup (English) and corrected missing-evidence counts

- All analysis scripts were translated to English (variable names, comments, printed output). Each script was run before and after the change; all numbers are identical. Conflict sample "type" values were renamed: gorunur -> visible, sessiz -> silent.
- `count_evidence.py` now uses whole-word matching by default (the `substring` argument reproduces the old count).
- Corrected missing-evidence counts (whole-word matching): 403 questions have no supporting passage; web search answers 81 of them (SEARCH MORE candidates); 282 are not solved by any action and not known without retrieval (natural REJECT candidates). These replace the earlier substring-based numbers (61 of 365, and 275).
- Source of the reported numbers: AUROC 0.797 / 0.759 / 0.837, learned-policy accuracies (58.41, 59.00, 60.41) and the cascade result (59.89%, 345 searches) come from `analyze_combined.py`. `policy_prototype.py` and `analyze_uncertainty.py` give slightly different values (e.g. 58.47, AUROC 0.747) because they use the original internal-only run (force2) and a single-score AUROC, respectively.

## Oct 14 - PopQA-Conflict v1

- Fixes after the pilot: questions whose text contains the gold answer are excluded (54); passage titles are corrupted together with the text; for person answers the last name is also replaced; only passages about the subject entity are counted and corrupted (title equals PopQA's s_wiki_title, or the subject name appears in the passage; one-word names require a title match).
- Entity matching changed the picture: 764 questions have at least one supporting passage about the subject; 177 have two or more (visible conflict) and 587 have exactly one (silent misinformation). Without entity matching, many "supporting" passages were about other entities that share the answer word.
- Full generation: 764 questions built, 6 unclean (the fake answer contains the gold answer, e.g. "American football" for "football") and dropped. PopQA-Conflict v1 = 758 questions (176 visible, 582 silent), file `experiments/popqa_conflict/popqa_conflict_v1.json`.
- Known limitations: answer substitution also changes proper names that contain the answer (e.g. "Japan National Railways" -> "Peru National Railways"); some PopQA labels are noisy (e.g. an actor listed as producer); visible conflicts use a single ratio (half of the supporting passages are corrupted).
