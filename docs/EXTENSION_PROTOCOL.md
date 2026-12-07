# Extension protocol (pre-specified)

**Status: written before the extension experiments were run.** Commit this file and `configs/extension.yaml` before running anything; any change after the first run is reported as a deviation. Nothing here is a result.

## Why the extension exists
The ICIMCIS 2026 run and the AIA run leave eight gaps (the numbers are from the two papers; see the thesis, Bab IV and Bagian "Keterbatasan"):

| # | Gap | Evidence in the existing runs | Experiment |
|---|---|---|---|
| G1 | Training seed variance unknown (one adapter, no recorded seed) | the same adapter gives 13,0 % (ICIMCIS) and 14,2 % (AIA) while the in-house baseline moved 16,3 % -> 14,3 % | X1 |
| G2 | Effect may be under-powered | 200 queries x 3 runs; effect 3,3 points | X9 (+X1) |
| G3 | Pairs differ in more than groundedness (context, temperature 1,8 vs 0,4/1,2, length) | chosen is longer in most pairs; rejected has no context | X2 |
| G4 | Only 234 of 693 pairs were used, selected by a length filter | 459 pairs dropped by max_length 1024 | X3 |
| G5 | Mandarin/CJK drift unexplained | CJK answers appear after DPO at lr 5e-5, beta 0,1 | X4 |
| G6 | TPS labels and the TPS flag were never checked against humans | LLM-judge agreement only | X5 |
| G7 | Part of the "hallucination" may be retrieval failure | retrieval quality not reported | X6 |
| G8 | No test of behaviour when the context lacks the answer; no deployed-system test | all questions answerable; no gate | X8, X7 |

## Common rules
* Evaluation set: the same 200 questions and stored contexts as the original Stage 4 (`precomputed_contexts.json`), unless stated.
* Primary outcome: composite flag of Stage 4 (`tps.hallucination_flag`), query = cluster, clustered sign-flip permutation (20 000), cluster bootstrap (1 000). Holm correction within each experiment's family of arm-vs-baseline tests.
* Training: LoRA r16/alpha32, beta 0,1, lr 5e-5, 1 epoch, effective batch 4 (identical to the original) unless the experiment varies it. Generation: T 0,4, top-p 0,9, repetition penalty 1,1, 200 new tokens.
* No result is used to change a threshold on the same data that reports it (X7 selects tau on a validation split of the questions, reports on the test split).
* Every failure of an experiment to run is reported; negative results are reported with the same prominence.

## X1 - training-seed variance
* Train the original 234-pair arm with seeds 11, 22, 33 (44, 55 if quota allows). Baseline: 5 generation seeds x 200 queries. Each adapter: 3 generation seeds.
* **H1:** DPO lowers the flag rate independent of the training seed.
* Supported if (i) the 95 % cluster-bootstrap CI of the mean-over-seeds effect excludes 0, (ii) the clustered permutation p (mean over seeds) < 0,05, and (iii) at least 80 % of the seeds have a negative effect. Otherwise: "not robust to the training seed". Report the between-seed SD and the variance shares (query, seed, query x seed, run).

## X2 - matched pair construction
Arms M0 (original), M1 (both sides grounded, one temperature, best vs worst TPS of 4 samples), M2 (grounded chosen vs ungrounded rejected at the same temperature), M3 (original pairs with word ratio <= 2). Yield per arm is reported, not tuned; arms are capped at 234 pairs; arms with < 30 pairs are not trained (reported as "insufficient yield").
* **H2:** the flag reduction of M0 is not produced by the temperature or length confound.
* Supported if M2 and M3 each retain >= 50 % of the M0 effect (point estimate) with the CI of their effect vs baseline excluding 0. If M1 cannot produce pairs, that itself is the finding: the TPS cannot rank grounded samples against each other.

## X3 - all pairs
Arms F_all (693, max_length 2048), F_clean, F_lenmatch, F_rand234 (234 of F_clean). **H3:** using all pairs changes the flag reduction by at most 3 points vs the 234-pair arm; the CJK count is reported per arm.

## X4 - drift grid
Pool F_clean; lr in {5e-6, 1e-5, 5e-5} x beta in {0,1; 0,3}. **H4:** the CJK drift disappears (0 CJK answers in 600) for at least one cell that keeps a negative flag effect. If so, the drift is a hyper-parameter artefact. The guarded decoder (ban CJK tokens, retry, abstain) is evaluated separately.

## X5 - human audit
60 pairs (4 strata x 15: small margin, chosen much longer, rejected scoring >= 0,50, random) and 120 responses (baseline/DPO x flagged/unflagged, 30 each), two annotators, blinded, A/B order randomised, Cohen's kappa between annotators. Pair label confirmed = annotator prefers the chosen answer (ties excluded and counted).
* **H5a:** the TPS label is confirmed in >= 80 % of non-tied pairs (lower Wilson bound >= 70 %). **H5b:** the flag has sensitivity and specificity >= 0,70 against the human label, and they differ by <= 10 points between baseline and DPO (otherwise the comparison is not like-for-like).

## X6 - retrieval audit
Document hit@1/3/6 from `sumber_file`, page hit@k if `gold_page` is added, reference-token coverage of the retrieved text. Report the flag rate for retrieval hits vs misses per model, and the floor if retrieval were perfect. No hypothesis test; descriptive.

## X7 - chatbot configurations
C0 base+RAG; C1 +strict prompt; C2 DPO; C3 base+strict+gate; C4 DPO+strict+gate+CJK guard. Questions split 30 % validation / 70 % test (seed 2026). tau_score selected on validation (grid 0,40-0,70) to minimise the hallucination rate among shown answers subject to over-refusal <= 10 %, using an **independent** label (LLM judge or the human labels), never the TPS itself. Reported on test: visible hallucination rate (hallucinated AND shown), coverage, over-refusal, AURC, AUROC of the TPS, latency.
* **H7:** C4 has a lower visible hallucination rate than C0 (Holm-corrected clustered test) with over-refusal <= 10 %. UAT: >= 8 participants (students and TU staff), 5 tasks, SUS; target SUS >= 68.

## X8 - unanswerable questions
Each question is paired with a retrieved context of another source document (question-question cosine < 0,45); 30 pairs are reviewed by hand. Expected behaviour: abstain. **H8:** the abstention recall of the gated system exceeds the plain DPO model by >= 20 points; over-refusal on answerable questions stays <= 10 %.

## X9 - power
Simulation of the clustered test with Beta-distributed per-query flag probability. Report the smallest n for 80 % power for 2/3/5/8-point reductions at the assumed and at the estimated heterogeneity.

## Reporting
Per experiment: the table (counts, not only percentages), the CI, the decision against the rule above (supported / not supported / inconclusive), deviations from this protocol.
