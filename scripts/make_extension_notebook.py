#!/usr/bin/env python3
"""python scripts/make_extension_notebook.py notebooks/extension_colab.ipynb"""
import json, sys
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# Extension experiments (thesis): close the gaps left by the ICIMCIS / AIA runs
Runtime: Colab **T4**. Every phase is resumable (results go to Google Drive, finished steps are skipped). Read `docs/EXTENSION_PROTOCOL.md` **before** running: decision rules are written there in advance.

| Phase | Experiment | Needs GPU | Rough T4 time (estimate, not measured) | Priority |
|---|---|---|---|---|
| P0 | X9 power analysis | no | minutes | 1 |
| P1 | X1 training-seed variance (3-5 adapters) | yes | 3 seeds: ~4-6 h; + baseline 5 generation seeds ~1.5 h | **1** |
| P2 | X5 human audit sheets / analysis | no | annotators: ~4-6 h each | **1** |
| P3 | X3 full-data arms | yes | ~6-9 h (max_length 2048 may OOM: lower to 1536) | **1** |
| P4 | X7 chatbot configurations + gate | yes | ~3-5 h | **1** |
| P5 | X8 unanswerable set | yes | ~1 h | **1** |
| P6 | X6 retrieval audit | no | minutes | **1** |
| P7 | X2 matched pairs | yes | ~8-12 h | 2 |
| P8 | X4 drift grid (6 adapters) | yes | ~8-12 h | 2 |

GPU phases (P1, P3, P4, P5, P7, P8) were **not run on a GPU when this package was written**; the logic around them is covered by unit tests with mocked models. If a cell fails, send the traceback.
""")
code("""
#@title 0. Setup
BASE_DRIVE = "/content/drive/MyDrive/Thesis-Agung_Prawoto-56225110019"  #@param {type:"string"}
REPO_URL   = "https://github.com/<account>/tps-audit"                   #@param {type:"string"}
import os, subprocess, sys
from google.colab import drive; drive.mount('/content/drive')
if not os.path.exists('/content/tps-audit'): subprocess.run(['git', 'clone', REPO_URL, '/content/tps-audit'], check=True)
os.chdir('/content/tps-audit'); sys.path.insert(0, 'src')
!pip -q install -r requirements-colab.txt gradio
try:
    from google.colab import userdata; os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
except Exception as e: print('No HF_TOKEN secret:', e)
# edit configs/default.yaml paths.eval_csv and configs/extension.yaml ext.x7_chatbot.strict_suffix BEFORE running P4.
OUT = f"{BASE_DRIVE}/EXTENSION_RUN"; os.makedirs(OUT, exist_ok=True)
""")
md("## P0. X9: power analysis (CPU)\nUses an assumed flag rate and query heterogeneity; re-run with the values estimated from your own runs (`--sigma-q`).")
code("!python scripts/run_extension.py power --out {OUT}/x9 --base-rate 0.15 --sigma-q 0.10")
md("## P1. X1: training-seed variance (GPU)\nRetrains the original 234-pair arm with seeds 11, 22, 33 (`--n-seeds 3`; drop the flag for all 5). The baseline is generated with 5 seeds.")
code("!python scripts/run_extension.py x1 --out {OUT}/x1 --n-seeds 3")
code("!python scripts/run_extension.py x1-analyze --responses {BASE_DRIVE}/EXTENSION_RUN/x1/responses_standardised.csv --out {OUT}/x1")
md("## P2. X5: human audit\nStep 1 builds BLIND sheets (give them to two annotators). Step 2, after both finish, analyses them. See `docs/ANNOTATION_GUIDE.md`.")
code("!python scripts/run_extension.py x5-sheets --out {OUT}/x5   # default: original baseline vs DPO responses (Stage 4 CSVs); add --responses to audit new runs")
code("# after annotation (rename the filled columns to *_r1 / *_r2 as described in the guide):\n!python scripts/run_extension.py x5-analyze --pairs-filled {OUT}/x5/pairs_filled.csv --pairs-key {OUT}/x5/key_pairs_SECRET.csv --resp-filled {OUT}/x5/resp_filled.csv --resp-key {OUT}/x5/key_responses_SECRET.csv --out {OUT}/x5")
md("## P3. X3: full-data arms (GPU)")
code("!python scripts/run_extension.py x3 --out {OUT}/x3")
md("## P4. X7: chatbot configurations C0-C4 (GPU)\nBuild the real components, run each configuration on the TEST split, choose tau on the VALIDATION split with an independent label (LLM judge from `judge.py`, or the human labels of X5).")
code("""
import pandas as pd, yaml
from tpsaudit import data_io, tps, config
from tpsaudit.ext import common
from tpsaudit.ext.chatbot import pipeline, eval_chatbot, backends
cfg = common.load_ext_cfg(); x7 = cfg['ext']['x7_chatbot']; prompts = common.load_prompts()
ev  = data_io.load_eval_csv(cfg['paths']['eval_csv']); ctxs = data_io.load_contexts(f"{BASE_DRIVE}/{cfg['paths']['eval_out_dir']}/precomputed_contexts.json")
embed = tps.default_embedder(cfg['scoring']['embed_model'])
gen = backends.HFGenerator(cfg['training']['base_model'], f"{BASE_DRIVE}/{x7['adapter_path']}", os.environ.get('HF_TOKEN'))
val_ids, test_ids = eval_chatbot.split_queries(ev.query_id, x7['validation_fraction'], x7['split_seed'])
rows = []
for name in x7['configs']:
    pipe = pipeline.Pipeline(retrieve=None, generate=gen, embed=embed, prompts=prompts, cfg_name=name, top_k=x7['top_k'], strict_suffix=x7['strict_suffix'],
                             escalation=x7['escalation_message'], guard_retries=x7['guard_max_retries'],
                             gate=pipeline.Gate(x7['tau_score'], x7['tau_grounding'], x7['tau_relevance']))
    for i, r in enumerate(ev.itertuples()):               # reuse the stored retrieval (same contexts as Stage 4) -> differences come from the components only
        o = pipe.answer(r.prompt, contexts=ctxs[i]); o.update(query_id=r.query_id, split='val' if r.query_id in val_ids else 'test'); rows.append(o)
    pd.DataFrame(rows).to_csv(f"{OUT}/x7/chatbot_answers.csv", index=False)
""")
code("""
# label the RAW answers independently (judge) -> column `halluc` (1 = unsupported). Option A: LLM judge (judge.py). Option B: human labels from X5.
# Then:
ans = pd.read_csv(f"{OUT}/x7/chatbot_answers.csv")            # must now contain `halluc`
val = ans[(ans.split=='val') & (ans.config=='C0')]
tau, feasible, tab = eval_chatbot.select_tau(val, x7['tau_grid'], 'halluc', x7['max_over_refusal']); print('tau selected on validation:', tau, 'feasible:', feasible); display(tab)
test = ans[ans.split=='test'].copy(); test['shown'] = ~test.abstained.astype(bool)
print(eval_chatbot.compare_configs(test.rename(columns={'halluc':'halluc'}), base='C0'))
""")
md("## P5. X8: unanswerable questions (GPU)")
code("!python scripts/run_extension.py x8 --out {OUT}/x8   # then open x8/unanswerable_review.csv and check the swapped pairs by hand")
md("## P6. X6: retrieval audit (CPU)\nAdd a `gold_page` column to the evaluation CSV (1-based page of the answer) for page-level hits; without it only document-level hits are computed.")
code("!python scripts/run_extension.py x6 --contexts {BASE_DRIVE}/OUTPUT_EVAL/precomputed_contexts.json --responses {OUT}/x1/responses_standardised.csv --out {OUT}/x6")
md("## P7/P8 (priority 2): X2 matched pairs and X4 drift grid (GPU, many hours)")
code("!python scripts/run_extension.py x2 --out {OUT}/x2")
code("!python scripts/run_extension.py x4 --out {OUT}/x4")
md("## UAT demo (optional): launch the chatbot UI for the usability test")
code("""
from tpsaudit.ext.chatbot import app_gradio
# retriever needs your Qdrant credentials and PDF folder:  backends.ColPaliQdrantRetriever(url, key, 'colpali_v13_hf_multivec_rag_index', f'{BASE_DRIVE}/Dataset')
# pipe = pipeline.Pipeline(retrieve=retriever, generate=gen, embed=embed, prompts=prompts, cfg_name='C4', ...); app_gradio.launch(pipe)
""")
json.dump({"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}, open(sys.argv[1], "w"), indent=1)
