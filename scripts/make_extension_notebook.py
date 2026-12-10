#!/usr/bin/env python3
"""python scripts/make_extension_notebook.py notebooks/extension_colab.ipynb
All settings live in the FIRST code cell of the notebook (no yaml editing). That cell builds a SETTINGS dict that overrides the yaml defaults;
it is saved to a JSON file and handed to every command with --settings."""
import json, sys
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# Extension experiments (thesis): close the gaps left by the ICIMCIS / AIA runs
Runtime: Colab **T4**. **All settings are in the first code cell (0. SETTINGS). Edit only that cell**; the yaml files only hold defaults and the pre-specified protocol. Every phase is resumable (results go to Google Drive, finished steps are skipped). **If you change a setting that a finished step used (seeds, max length, lr, beta), delete that step's folder under EXTENSION_RUN first**, otherwise the old files are reused. Read `docs/EXTENSION_PROTOCOL.md` before running: decision rules are written there in advance.

| Phase | Experiment | GPU | Rough T4 time (estimate, not measured) | Priority |
|---|---|---|---|---|
| P0 | X9 power analysis | no | minutes | 1 |
| P1 | X1 training-seed variance | yes | 3 seeds: ~4-6 h; + baseline 5 generation seeds ~1.5 h | **1** |
| P2 | X5 human audit sheets / analysis | no | annotators: ~4-6 h each | **1** |
| P3 | X3 full-data arms | yes | ~6-9 h (max_length 2048 may OOM: lower X3_MAX_LENGTH) | **1** |
| P4 | X7 chatbot configurations + gate | yes | ~3-5 h | **1** |
| P5 | X8 unanswerable set | yes | ~1 h | **1** |
| P6 | X6 retrieval audit | no | minutes | **1** |
| P7 | X2 matched pairs | yes | ~8-12 h | 2 |
| P8 | X4 drift grid | yes | ~8-12 h | 2 |

GPU phases were **not run on a GPU when this package was written**; the logic around them is covered by unit tests with mocked models. If a cell fails, send the traceback.
""")
code('''
#@title 0. SETTINGS  (edit ONLY this cell, then Runtime > Run all / run cells in order)
# ---------------- where things are ----------------
BASE_DRIVE   = "/content/drive/MyDrive/Thesis-Agung_Prawoto-56225110019"   # root folder on Google Drive
REPO_URL     = "https://github.com/<account>/tps-audit"                     # your repository (with the extension files)
EVAL_CSV     = "<PUBLISHED_SHEET_CSV_URL or path to the 200-question CSV>"  # REQUIRED: the same evaluation questions Stage 4 used
PAIRS_CSV    = "DPO/dpo_dataset_output.csv"          # relative to BASE_DRIVE: the 693 preference pairs
EVAL_OUT_DIR = "OUTPUT_EVAL"                         # relative to BASE_DRIVE: holds evaluation_per_sample_epoch*.csv and precomputed_contexts.json
ADAPTER_ORIG = "Dataset/qwen2-7b-dpo-lora-adapter"   # relative to BASE_DRIVE: the original adapter (X7, X8)
INITIAL_RUN_N_PAIRS = 86                             # pairs of the initial run (the rest = extended run)
BASE_MODEL   = "Qwen/Qwen2-7B-Instruct"

# ---------------- checkpoints (GPU phases) ----------------
CHECKPOINT_DIR   = "/content/ckpt"   # LOCAL Colab disk: Trainer checkpoints (~0.5 GB each) stay here and are deleted when the arm finishes; only the ~0.17 GB adapter goes to Drive.
                                     # A runtime reset loses at most the arm being trained. Set "" to keep checkpoints on Drive (needs ~1 GB free per arm while training).
CHECKPOINT_EVERY = 10                # optimizer steps between checkpoints

# ---------------- X1: training-seed variance ----------------
TRAIN_SEEDS        = [11, 22, 33]                    # add 44, 55 if quota allows
BASELINE_GEN_SEEDS = [101, 102, 103, 104, 105]
ADAPTER_GEN_SEEDS  = [101, 102, 103]

# ---------------- X2 / X3 / X4 ----------------
X2_MAX_QUESTIONS   = 900                             # generation budget for M1/M2 candidates
X3_MAX_LENGTH      = 2048                            # lower to 1536 / 1024 if the T4 runs out of memory (report it as a deviation)
X4_LEARNING_RATES  = [5e-6, 1e-5, 5e-5]
X4_BETAS           = [0.1, 0.3]

# ---------------- X5 human audit ----------------
X5_N_PAIRS, X5_N_RESPONSES = 60, 120

# ---------------- X6 retrieval ----------------
X6_KS = [1, 3, 6]

# ---------------- X7 chatbot ----------------
STRICT_SUFFIX  = "Jawab hanya dari konteks. Jika informasi tidak ada pada konteks, katakan bahwa informasi tidak ditemukan dan sarankan menghubungi staf TU."   # <- PASTE the exact strict prompt used before
ESCALATION     = "Informasi ini belum dapat dipastikan dari dokumen yang tersedia. Silakan hubungi staf Tata Usaha FASILKOM."
CONFIGS        = ["C0", "C1", "C2", "C3", "C4"]
TOP_K          = 3
TAU_SCORE, TAU_GROUNDING, TAU_RELEVANCE = 0.50, 0.20, 0.35
TAU_GRID       = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
MAX_OVER_REFUSAL, VALIDATION_FRACTION, SPLIT_SEED = 0.10, 0.30, 2026
GUARD_MAX_RETRIES = 2

# ---------------- X8 unanswerable ----------------
X8_MAX_COSINE = 0.45

# ---------------- X9 power ----------------
POWER_BASE_RATE, POWER_SIGMA_Q = 0.15, 0.10          # replace SIGMA_Q with the value estimated from your per-query data

# ---------------- demo / UAT only (leave empty otherwise) ----------------
QDRANT_URL, QDRANT_KEY, QDRANT_COLLECTION, PDF_DIR = "", "", "colpali_v13_hf_multivec_rag_index", f"{BASE_DRIVE}/Dataset"

# ---------------- assembled overrides (do not edit) ----------------
SETTINGS = {
  "paths": {"base_drive": BASE_DRIVE, "pairs_csv": PAIRS_CSV, "eval_out_dir": EVAL_OUT_DIR, "adapter_orig": ADAPTER_ORIG, "eval_csv": EVAL_CSV},
  "data": {"initial_run_n_pairs": INITIAL_RUN_N_PAIRS},
  "training": {"base_model": BASE_MODEL, "checkpoint": {"dir": CHECKPOINT_DIR, "every": CHECKPOINT_EVERY, "keep": 1}},
  "ext": {
    "x1_seeds": {"seeds": TRAIN_SEEDS, "baseline_gen_seeds": BASELINE_GEN_SEEDS, "adapter_gen_seeds": ADAPTER_GEN_SEEDS},
    "x2_matched": {"max_questions": X2_MAX_QUESTIONS},
    "x3_fulldata": {"max_length": X3_MAX_LENGTH},
    "x4_drift": {"learning_rates": X4_LEARNING_RATES, "betas": X4_BETAS},
    "x5_human_audit": {"n_pairs": X5_N_PAIRS, "n_responses": X5_N_RESPONSES},
    "x6_retrieval": {"ks": X6_KS},
    "x7_chatbot": {"configs": CONFIGS, "top_k": TOP_K, "tau_score": TAU_SCORE, "tau_grounding": TAU_GROUNDING, "tau_relevance": TAU_RELEVANCE, "tau_grid": TAU_GRID,
                   "max_over_refusal": MAX_OVER_REFUSAL, "validation_fraction": VALIDATION_FRACTION, "split_seed": SPLIT_SEED, "guard_max_retries": GUARD_MAX_RETRIES,
                   "strict_suffix": STRICT_SUFFIX, "escalation_message": ESCALATION, "adapter_path": ADAPTER_ORIG},
    "x8_unanswerable": {"max_cosine": X8_MAX_COSINE},
  },
}
''')
code("""
#@title 1. Setup (no edits needed)
import os, sys, json, subprocess
from google.colab import drive; drive.mount('/content/drive')
if not os.path.exists('/content/tps-audit'): subprocess.run(['git', 'clone', REPO_URL, '/content/tps-audit'], check=True)
os.chdir('/content/tps-audit'); sys.path.insert(0, 'src')
!pip -q install -r requirements-colab.txt gradio
!nvidia-smi -L || echo '>>> NO GPU: Runtime > Change runtime type > T4 GPU (GPU phases P1, P3, P4, P5, P7, P8 will refuse to start)'
try:
    from google.colab import userdata; os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
except Exception as e: print('No HF_TOKEN secret (needed for gated models):', e)
OUT = f"{BASE_DRIVE}/EXTENSION_RUN"; os.makedirs(OUT, exist_ok=True)
SETTINGS_FILE = f"{OUT}/settings.json"; json.dump(SETTINGS, open(SETTINGS_FILE, 'w'), indent=1, ensure_ascii=False)   # kept next to the results: the exact settings of this run
os.environ['EXT_SETTINGS'] = SETTINGS_FILE
print('settings saved to', SETTINGS_FILE)
""")
md("## P0. X9: power analysis (CPU)")
code("!python scripts/run_extension.py power --out {OUT}/x9 --base-rate {POWER_BASE_RATE} --sigma-q {POWER_SIGMA_Q}")
md("## P1. X1: training-seed variance (GPU)\nSeeds, generation seeds: see SETTINGS.")
code("!python scripts/run_extension.py x1 --out {OUT}/x1")
code("!python scripts/run_extension.py x1-analyze --responses {OUT}/x1/responses_standardised.csv --out {OUT}/x1")
md("## P2. X5: human audit\nStep 1 builds BLIND sheets (give them to two annotators). Step 2, after both finish, analyses them. See `docs/ANNOTATION_GUIDE.md`.")
code("!python scripts/run_extension.py x5-sheets --out {OUT}/x5   # default: original baseline vs DPO responses (Stage 4 CSVs); add --responses to audit new runs")
code("# after annotation (columns *_r1 / *_r2 as described in the guide):\n!python scripts/run_extension.py x5-analyze --pairs-filled {OUT}/x5/pairs_filled.csv --pairs-key {OUT}/x5/key_pairs_SECRET.csv --resp-filled {OUT}/x5/resp_filled.csv --resp-key {OUT}/x5/key_responses_SECRET.csv --out {OUT}/x5")
md("## P3. X3: full-data arms (GPU)")
code("!python scripts/run_extension.py x3 --out {OUT}/x3")
md("## P4. X7: chatbot configurations C0-C4 (GPU)\nRuns each configuration on all queries (the retrieval stored in Stage 4 is reused so differences come from the components only), then selects tau on the VALIDATION split with an independent label and reports on the TEST split.")
code("""
import pandas as pd
from tpsaudit import data_io, tps
from tpsaudit.ext import common
from tpsaudit.ext.chatbot import pipeline, eval_chatbot, backends
cfg = common.load_ext_cfg(overrides=SETTINGS); x7 = cfg['ext']['x7_chatbot']; prompts = common.load_prompts()
ev    = data_io.load_eval_csv(EVAL_CSV)
ctxs  = data_io.load_contexts(f"{BASE_DRIVE}/{EVAL_OUT_DIR}/precomputed_contexts.json"); assert len(ctxs) == len(ev)
embed = tps.default_embedder(cfg['scoring']['embed_model'])
gen   = backends.HFGenerator(BASE_MODEL, f"{BASE_DRIVE}/{ADAPTER_ORIG}", os.environ.get('HF_TOKEN'))
val_ids, test_ids = eval_chatbot.split_queries(ev.query_id, VALIDATION_FRACTION, SPLIT_SEED)
os.makedirs(f"{OUT}/x7", exist_ok=True); ANS = f"{OUT}/x7/chatbot_answers.csv"
prev = pd.read_csv(ANS) if os.path.exists(ANS) else pd.DataFrame()      # RESUME: answers already saved are not generated again
rows = prev.to_dict('records'); done = set(zip(prev.get('config', []), prev.get('query_id', []))); print('already done:', len(done))
for name in CONFIGS:
    pipe = pipeline.Pipeline(retrieve=None, generate=gen, embed=embed, prompts=prompts, cfg_name=name, top_k=TOP_K, strict_suffix=STRICT_SUFFIX,
                             escalation=ESCALATION, guard_retries=GUARD_MAX_RETRIES, gate=pipeline.Gate(TAU_SCORE, TAU_GROUNDING, TAU_RELEVANCE))
    for i, r in enumerate(ev.itertuples()):
        if (name, r.query_id) in done: continue
        o = pipe.answer(r.prompt, contexts=ctxs[i]); o.update(query_id=r.query_id, split='val' if r.query_id in val_ids else 'test'); rows.append(o)
        if len(rows) % 10 == 0: pd.DataFrame(rows).to_csv(ANS, index=False)          # checkpoint every 10 answers
    pd.DataFrame(rows).to_csv(ANS, index=False)
""")
code("""
# label the RAW answers independently -> column `halluc` (1 = unsupported): LLM judge (judge.py) or the human labels of X5. NOT the TPS itself.
ans = pd.read_csv(f"{OUT}/x7/chatbot_answers.csv")            # must now contain `halluc`
val = ans[(ans.split == 'val') & (ans.config == 'C0')]
tau, feasible, tab = eval_chatbot.select_tau(val, TAU_GRID, 'halluc', MAX_OVER_REFUSAL, TAU_GROUNDING, TAU_RELEVANCE); print('tau selected on validation:', tau, 'feasible:', feasible); display(tab)
test = ans[ans.split == 'test'].copy(); test['shown'] = ~test.abstained.astype(bool)
print(eval_chatbot.compare_configs(test, base='C0'))
""")
md("## P5. X8: unanswerable questions (GPU)")
code("!python scripts/run_extension.py x8 --out {OUT}/x8   # then open x8/unanswerable_review.csv and check the swapped pairs by hand")
md("## P6. X6: retrieval audit (CPU)\nAdd a `gold_page` column (1-based page of the answer) to the evaluation CSV for page-level hits; without it only document-level hits are computed.")
code("!python scripts/run_extension.py x6 --responses {OUT}/x1/responses_standardised.csv --out {OUT}/x6")
md("## P7/P8 (priority 2): X2 matched pairs and X4 drift grid (GPU, many hours)")
code("!python scripts/run_extension.py x2 --out {OUT}/x2")
code("!python scripts/run_extension.py x4 --out {OUT}/x4")
md("## Housekeeping: free Google Drive space (run any time; only touches arms that are finished)\nDeletes old `checkpoint-*` folders of finished arms (left by earlier versions). Then empty the Drive Trash (drive.google.com > Trash), deleted files still count against your quota until then.")
code("!python scripts/run_extension.py cleanup --out {OUT} --dry-run   # first look; remove --dry-run to delete")
md("## UAT demo (optional): launch the chatbot UI for the usability test")
code("""
from tpsaudit.ext.chatbot import app_gradio
retriever = backends.ColPaliQdrantRetriever(QDRANT_URL, QDRANT_KEY, QDRANT_COLLECTION, PDF_DIR)
pipe = pipeline.Pipeline(retrieve=retriever, generate=gen, embed=embed, prompts=prompts, cfg_name='C4', top_k=TOP_K, strict_suffix=STRICT_SUFFIX, escalation=ESCALATION,
                         guard_retries=GUARD_MAX_RETRIES, gate=pipeline.Gate(TAU_SCORE, TAU_GROUNDING, TAU_RELEVANCE))   # set TAU_SCORE to the tau selected on validation
app_gradio.launch(pipe, log_path=f"{OUT}/x7/uat_log.csv")
""")
json.dump({"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}, open(sys.argv[1], "w"), indent=1)
