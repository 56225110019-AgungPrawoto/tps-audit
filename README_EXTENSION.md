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
**All settings are in the first code cell of `notebooks/extension_colab.ipynb` ("0. SETTINGS"); do not edit the yaml files.** That cell builds a `SETTINGS` dict, the setup cell saves it as `EXTENSION_RUN/settings.json` (the exact settings of the run) and every command receives it through `--settings` (or the `EXT_SETTINGS` environment variable). The yaml files only hold defaults and the pre-specified protocol.
1. Set `BASE_DRIVE`, `REPO_URL`, and `EVAL_CSV` (the same 200-question CSV Stage 4 used); check `PAIRS_CSV`, `EVAL_OUT_DIR`, `ADAPTER_ORIG`.
2. Paste the exact strict prompt used earlier into `STRICT_SUFFIX` (the shipped text is a stand-in).
3. Optionally add a `gold_page` column (1-based) to the evaluation CSV.
4. Commit `docs/EXTENSION_PROTOCOL.md` before running (the decision rules must exist before the results). Changing seeds, grids or thresholds in SETTINGS after seeing results is a deviation and must be reported.
5. Recruit two annotators (X5) and at least 8 UAT participants (X7).

## Priorities
P1: X9, X1 (3 seeds), X5, X3, X7, X8, X6. P2: X2, X4. Rough T4 times are in the notebook header (estimates, not measurements).

## Run
Open `notebooks/extension_colab.ipynb`; from a terminal: `python scripts/run_extension.py <cmd> --settings settings.json`. `pytest -q tests` runs everything that does not need a GPU.
