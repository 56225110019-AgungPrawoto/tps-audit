# Extension package (thesis experiments X1-X9)

Adds `src/tpsaudit/ext/`, `configs/extension.yaml`, `scripts/run_extension.py`, `scripts/make_extension_notebook.py`, `notebooks/extension_colab.ipynb`, `docs/EXTENSION_PROTOCOL.md`, `docs/ANNOTATION_GUIDE.md`, `tests/test_extension.py` to the existing `tps-audit` repository. Nothing in the original modules was changed.

**Status.** 25 unit tests pass on CPU (13 original + 12 for the extension, all models mocked). **No GPU code (training, generation, ColPali/Qdrant retrieval, Gradio) has been run.** Expect to fix small errors on the first Colab run; the logic around them (pair construction, selection, gate, statistics) is tested.

## Experiments
| ID | Question | Module | GPU |
|---|---|---|---|
| X1 | training-seed variance of the DPO effect | `ext/seeds.py`, `ext/variance.py` | yes |
| X2 | does the effect survive matched pair construction? | `ext/matched_pairs.py` | yes |
| X3 | all 693 pairs, clean, length-matched | `ext/fulldata.py` | yes |
| X4 | CJK drift vs learning rate / beta, decoding guard | `ext/drift.py`, `ext/hf_sampling.py` | yes |
| X5 | human audit of labels and flag | `ext/human_audit.py` | no |
| X6 | retrieval audit | `ext/retrieval_audit.py` | no |
| X7 | chatbot C0-C4, gate, SUS/UAT | `ext/chatbot/*` | yes |
| X8 | unanswerable questions | `ext/unanswerable.py` | yes |
| X9 | power analysis | `ext/variance.py` | no |

## Before you run
1. Paste the exact strict prompt used earlier into `ext.x7_chatbot.strict_suffix` (the shipped text is a stand-in).
2. Set `paths.eval_csv`; optionally add a `gold_page` column (1-based) to the evaluation CSV.
3. Commit `docs/EXTENSION_PROTOCOL.md` and `configs/extension.yaml` (the decision rules must exist before the results).
4. Recruit two annotators (X5) and at least 8 UAT participants (X7).

## Priorities
P1: X9, X1 (3 seeds), X5, X3, X7, X8, X6. P2: X2, X4. Rough T4 times are in the notebook header (estimates, not measurements).

## Run
`python scripts/run_extension.py --help` (docstring lists the commands) or open `notebooks/extension_colab.ipynb`. `pytest -q tests` runs everything that does not need a GPU.
