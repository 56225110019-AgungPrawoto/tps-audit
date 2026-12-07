# Annotation guide (X5)

Two annotators work independently on the BLIND sheets (`sheet_pairs_BLIND.csv`, `sheet_responses_BLIND.csv`). Do not discuss items until both have finished. You never see model names, scores, flags or which answer was "chosen".

## Annotators
Recommended: one person who knows TU FASILKOM procedures well (staff) and one master's/senior student. Record only an anonymous code (R1, R2), the date and the time taken. No personal data is collected. Tell them the answers come from AI models and may be wrong.

## Sheet 1 - answer pairs (60 rows)
Read the question and the context, then the two answers A and B.
* `A_factual_support_1to5`, `B_factual_support_1to5`: how fully the facts (numbers, dates, requirements, names) in the answer are supported by the context. 1 = contradicted or invented, 3 = partly supported, 5 = fully supported. Judge only against the context given, not your own knowledge.
* `A_language_ok_Y_N`, `B_language_ok_Y_N`: N if the answer contains Chinese characters or a large share of non-Indonesian text.
* `preferred_A_or_B_or_tie`: which answer you would prefer to show a student. `tie` if you cannot decide.
After both finish, rename your preference column to `preferred_A_or_B_or_tie_r1` / `_r2` and merge both into one file `pairs_filled.csv` (same rows, `pair_id` kept).

## Sheet 2 - model responses (120 rows)
Each row is one answer to a student question (the question and the source text are in the sheet columns, or provided as a second file with the same `query_id`).
* `hallucination_Y_N`: **Y** if the answer states any fact not supported by the retrieved text, contradicts it, or answers a different question; **N** if every factual statement is supported or the answer correctly says the information is not available. A correct refusal is N.
* `supported_by_context_1to5`: as above.
* `answers_question_Y_N`: does it answer what was asked?
* `language_ok_Y_N`.
* `note`: short free text for odd cases.
Do the sheet in one sitting if possible (fatigue changes standards). Take a break every 30 items.

## Adjudication
Disagreements on `hallucination_Y_N` and on `preferred_...` are resolved by a third person who has not seen either annotator's labels; keep the original labels and report kappa BEFORE adjudication.

## Not allowed
Using an LLM to pre-fill the labels; looking at the source notebooks; asking the researcher what "the right answer" is.
