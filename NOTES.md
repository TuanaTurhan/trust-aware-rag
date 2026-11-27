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

## Oct 14 - CRAG on PopQA-Conflict v1 (748 questions)

- Clean vs conflict (same questions, same pipeline): accuracy 70.9% -> 37.3%; 32.5% of answers repeat the injected fake answer; "other wrong" stays at about 30%.
- Visible conflicts: 69.1% -> 53.7% correct, 14.8% misled. Silent misinformation: 71.3% -> 32.8% correct, 37.4% misled.
- Of the questions answered correctly in the clean variant, 19.6% (visible) and 46.4% (silent) are misled in the conflict variant.
- CRAG's evaluator does not notice the misinformation: action distribution is almost identical (silent: Correct 56.8% / Ambiguous 34.5% / Incorrect 8.7% clean vs 56.8% / 34.1% / 9.0% conflict). A corrupted passage is still relevant, so CRAG keeps using it and does not search the web, although the web knowledge is clean.
- Clean accuracy (70.9%) is not comparable to CRAG's 59.8%: only questions with at least one supporting passage are included, and PopQA's passages are used instead of CRAG's retrieval.
- Full output: experiments/popqa_conflict/crag_conflict_results.txt

## Oct 15 - Uncertainty on PopQA-Conflict v1

- Misled answers are generated with higher confidence than correct ones (mean log-prob per token: correct -0.129, misled -0.106, other wrong -0.206).
- Confidence cannot separate correct from misled answers: AUROC 0.48 (visible), 0.38 (silent), 0.40 (all); below 0.5 means misled answers look more confident.
- For questions correct in the clean variant and misled in the conflict variant (216), confidence barely changes (-0.095 -> -0.103) and rises in 42% of them.
- AUROC of confidence for answer correctness: 0.781 on clean passages vs 0.545 on corrupted passages.
- Conclusion: like relevance, uncertainty is blind to injected misinformation (the model is confidently wrong), while it still flags ordinary errors. This motivates a separate conflict signal and the VERIFY action.
- Full output: experiments/popqa_conflict/crag_conflict_uncertainty.txt

## Oct 15 - Forced actions on PopQA-Conflict v1

- Accuracy (all 748): clean CRAG 70.9 / internal 69.5 / combined 71.0 / web 57.1; conflict CRAG 37.3 / internal 28.9 / combined 51.5 / web 57.1. Web knowledge is unchanged, so web gives the same 57.1 on both variants and is never misled.
- No fixed action works for both: always-web loses 14 points on clean passages but gains 20 points over CRAG on corrupted ones.
- Of the 243 questions CRAG is misled on, web search answers 49.8% correctly (visible 70.8%, silent 47.5%), combined 37.4%, internal 0.4%.
- Oracle (best of internal/combined/web): clean 82.0 vs CRAG 70.9 (gap 11 points); conflict 65.0 vs CRAG 37.3 (gap 28 points).
- Visible conflicts: combined knowledge lowers the misled rate from 20.4% (internal) to 7.4%, a first hint that a second source helps (VERIFY).
- Conclusion: the right action depends on detecting misinformation; neither relevance nor uncertainty can do it -> conflict signal next.
- Full output: experiments/popqa_conflict/crag_conflict_forced.txt

## Oct 22 - Unity partition change

- Unity splits the GPU queues: GPUs with >= 40 GB move to gpu-highvram / gpu-preempt-highvram (from Oct 27). All SLURM files now use --partition=gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt (tested with sbatch --test-only).

## Oct 22 - Conflict signal v1 (answer-level NLI)

- Model: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (free, local). CRAG's answer becomes a claim ('The answer to the question "<q>" is <answer>.'); for each passage NLI gives P(entailment) and P(contradiction). Script: nli_conflict_signal.py (GPU, a few minutes), run_nli_signal.slurm.
- Correct vs misled (conflict variant, AUROC): relevance 0.35, uncertainty 0.40, NLI conflict (support x contradiction) 0.64. NLI is the only signal above chance.
- Over all 10 passages NLI is too noisy: some passage contradicts the answer in 81-95% of questions, even on clean passages, because most passages are about other entities.
- Restricted to passages about the subject (2.5 of 10 on average; same rule as the dataset): alarm (max P(contradiction) > 0.5) on clean passages drops to 17.9% (visible) / 10.5% (silent). On the conflict variant it flags 87.5% of misled answers in visible conflicts but only 23.7% in silent misinformation.
- Conclusion: verification against the passages can catch visible conflicts but not silent misinformation (nothing contradicts the false passage), which supports VERIFY for visible conflicts and SEARCH MORE for silent ones. When the model answers correctly against a corrupted single passage, the alarm fires in 75.5% (answer disagrees with the only evidence), a possible SEARCH MORE trigger.
- Limitation: the subject mask uses PopQA's s_wiki_title, the same rule used to place the corruptions; a real system needs entity linking, and misinformation could also appear in other passages. These numbers show what well-scoped NLI can do.
- Outputs: conflict_nli_all_passages.txt, conflict_nli_subject_passages.txt

## Oct 14 - PopQA-Conflict v1 update and CRAG inputs

- A supporting passage must now contain the gold answer in its text, not only in its title, because CRAG does not see titles. PopQA-Conflict v1 is now 748 questions (162 visible, 586 silent); this replaces the 758 reported in the earlier entry.
- CRAG's data/popqa/test_popqa.txt uses a different retrieval than PopQA's ctxs (6838 passages at the same position, 135 moved, 6689 not found). Both CRAG runs therefore use the PopQA passages: a clean variant (original passages) and a conflict variant (corrupted passages), each with knowledge refinement in selection mode and CRAG's original web knowledge. The only difference between the two runs is the injected misinformation.
- Files: prepare_crag_inputs.py (builds crag_inputs/, not tracked), run_conflict_popqa.slurm, run_conflict_forced(_rest).slurm, analyze_conflict_results.py, analyze_conflict_uncertainty.py, analyze_conflict_forced.py.

## Nov 5 - SEARCH MORE trigger (no GPU)

- Cues: single source (at most 1 subject passage supports the answer, NLI) and disagreement (closed-book answer does not mention the answer given with passages; rough word-overlap check).
- Single source fires on 71.1% of clean answers and on about 90% of silent answers, both correct (91.1%) and misled (90.4%): it cannot separate them, because silent questions have one supporting passage in the clean variant too.
- Disagreement separates misled from correct silent answers (78.5% vs. 26.0%) but still fires on 48.7% of clean answers.
- Mini policy "web if the cue fires, else CRAG": conflict accuracy 37.3% -> 49-56% and misled 32.5% -> 0.4-10.6%, but clean accuracy drops from 70.9% to 57.8-63.2%. No cue meets "no loss on clean" on its own.
- Next: NLI-based disagreement (closed-book vs. answer) and combining the cues with relevance and uncertainty in the decision rule instead of a hard trigger.
- Output: experiments/popqa_conflict/search_trigger_results.txt

## Nov 5 - NLI on the draft answer

- nli_draft_signal.py (GPU, a few minutes) computes, for the draft answer (internal-only run), P(entailment) and P(contradiction) for each passage, and for the model's closed-book answer. Output: crag_inputs/{clean,conflict}/nli_draft.json.
- Disagreement between the closed-book answer and the draft (closed-book contradicts draft, P > 0.5), compared with the word-overlap check: fires on 61.4% (NLI) vs. 49.9% (overlap) of clean answers; on 91.7% vs. 77.3% of misled silent drafts and 93.9% vs. 63.6% of misled visible drafts; on 19.3% vs. 15.6% of correct silent drafts.
- NLI catches misled answers much better, but false alarms on clean passages rise, because the closed-book answer is often wrong for long-tail questions (e.g. Henry Feilden: closed-book "doctor", gold "politician"). Decision for VERIFY: closed-book agreement is only a small bonus; NLI support and contradiction from the passages are the main cues (as suggested by the advisor).
- SLURM: since Oct 27, the high-VRAM GPUs are only in gpu-highvram / gpu-preempt-highvram, so job files now list only these partitions.

## 2026-11-06: VERIFY second candidate
- Job 66832230 (run_verify_candidates.slurm): generator answers again using only the
  contradicting subject passages -> crag_inputs/{v}/verify_alt.txt, NLI -> nli_alt.json.
- check_second_candidate.py -> second_candidate_results.txt
  (triggered questions only; rows = draft label, columns = second candidate label).
- Conflict visible (103 triggered): misled draft -> correct second candidate in 23/29.
  Correct draft -> fake second candidate in 29/56 (risk: the rule must keep the draft).
- Conflict silent (108 triggered): misled draft -> correct only 7/57, "other" 50/57.
  The only correct passage was replaced, so VERIFY cannot fix silent cases -> SEARCH MORE.
- Clean (106 triggered): no misled drafts; 24 wrong drafts get a correct second candidate,
  52 correct drafts get a wrong one -> the rule must be conservative.
- Next: steps 4-5 (NLI support - contradiction weighted by T5 relevance, small
  closed-book bonus; clear winner -> answer, else SEARCH MORE), then compare with CRAG.

## 2026-11-12: VERIFY steps 4-5 and first comparison with CRAG
- verify_decide.py: full v1 policy. Triggered -> VERIFY (score = mean NLI
  entail - contra over the subject passages that support/contradict the
  draft + 0.1 * closed-book agreement; margin 0.05, tie -> SEARCH MORE).
  Not triggered -> USE if >=1 subject passage supports the draft and the
  draft confidence (mean token log-prob) is above the threshold, else
  SEARCH MORE (web answer = output_force0). Thresholds chosen with
  web searches <= CRAG.
- Scoring variants (verify_diagnose.py): relevance weighting picks the
  correct second candidate only 5-6/30 times, unweighted subject mean 17/30.
  The fake passage is on-topic, so T5 gives it high relevance (same
  weakness as CRAG). Earlier runs: verify_results_all10.txt,
  verify_results_subject.txt (older script versions, draft only for
  non-triggered questions).
- verify_cv.py: 5-fold CV on all 748 questions, McNemar exact test vs CRAG.
  Clean 71.5 -> 74.5 (p=0.030), visible 54.9 -> 63.6 (p=0.044),
  silent 33.6 -> 35.2 (p=0.39), conflict all 38.2 -> 41.3 (p=0.052).
  Misled: visible 14.8 -> 10.5, conflict all 32.1 -> 29.4.
  Web searches: clean 298 -> 218, conflict 301 -> 320 (total 599 -> 538).
- CRAG+VERIFY (ablation): visible 61.7 (p=0.08), lowest misled (27.7 all),
  clean 70.5 (-1.0). VERIFY helps as a module, best with our own decision.
- Silent is still the open problem: the fake passage supports the draft
  and the model is confident, so the system rarely searches.

## 2026-11-27: Automatic subject-passage selection (plan item 13)
- select_subject_auto.py: subject name from the question (14 PopQA templates),
  passage is a subject passage if the name is in its title/text as the system
  sees it; no match -> top-3 by T5 (fallback). Same selection as metadata:
  visible 89-93%, silent 82%; fake passages picked: visible 171/179, silent 557/586.
- prepare_verify_inputs.py auto -> verify_knowledge_auto, verify_trigger_auto.json;
  job 2328644 -> verify_alt_auto.txt, nli_alt_auto.json. VERIFY triggers:
  conflict visible 103 (same), conflict silent 108 -> 175, clean silent 70 -> 137.
- verify_cv.py with SUBJECT_MODE = meta / auto / auto_search (5-fold CV, vs CRAG):
  meta:        clean 74.3, visible 62.3, silent 37.0, all 42.5 (p=0.006), web 552
  auto:        clean 73.5, visible 59.9, silent 36.7, all 41.7 (p=0.027), web 483
  auto_search: clean 71.5, visible 59.9, silent 35.2, all 40.5 (p=0.17), web 544
  (CRAG: clean 71.5, visible 54.9, silent 33.6, all 38.2, web 599)
- Main result for the thesis: auto (no metadata). Still better than CRAG in every
  group, significant on all corrupted questions, 19% fewer web searches.
  Metadata = upper bound (about +1 point).
- auto_search (no subject passage -> SEARCH MORE): lowest misled (26.6%) but lower
  accuracy; some fallback questions had enough evidence, and the forced searches
  use the web budget, so thresholds get stricter elsewhere.
