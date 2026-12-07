"""Generic train -> generate -> standardise loop used by X1-X4. GPU code: NOT run on a GPU when written. Everything resumes (adapters and per-(arm, run) response files are skipped if present)."""
import json, os
from pathlib import Path
import pandas as pd
from .. import selection, train_dpo, generate, audit
from . import common

def original_training_set(cfg, pairs, prompts, tok):
    """The 234 training pairs. selection.mode == length_filter: pairs surviving the max_length filter under the rule that reproduces 234 (HYPOTHESIS of the paper
    code, see selection.calibrate). If no rule reproduces the target, falls back to a seeded random sample of n_train and says so (returned as `how`)."""
    t = cfg["training"]["selection"]; L = t["max_length"]; n = t["n_train"]
    if t["mode"] == "length_filter":
        render, count = selection.qwen_counters(tok); lens = selection.token_lengths(pairs, prompts, render, count); cal = selection.calibrate(lens, L, n)
        hit = cal[cal.matches_log]
        if len(hit):
            return selection.survivors(pairs, lens, hit.rule.iloc[0], L), f"length_filter:{hit.rule.iloc[0]}"
    return audit.select_pairs(pairs, n, "random", cfg["training"]["seed"]), "random_fallback"

def cap(df, n, seed=42):
    return df if len(df) <= n else df.sample(n=n, random_state=seed).sort_index()

def _run_worker(cfg, prompts, df, d, seed, hf_token):
    """One arm = one subprocess (empty GPU every time). Output streams to the notebook; the result is read back from train_summary.json."""
    import subprocess, sys
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / "train_pairs.csv").write_text(df.to_csv(index=False), encoding="utf8")
    (d / "job.json").write_text(json.dumps({"cfg": cfg, "prompts": prompts, "seed": seed, "out_dir": str(d)}, default=str), encoding="utf8")
    src = str(Path(__file__).resolve().parents[2]); env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if hf_token:
        env["HF_TOKEN"] = hf_token
    r = subprocess.run([sys.executable, "-m", "tpsaudit.ext.train_worker", str(d / "job.json")], env=env)
    if r.returncode != 0 or not (d / "train_summary.json").exists():
        raise RuntimeError(f"training worker for {d.name} failed (exit code {r.returncode}); the traceback is printed above. Exit code -9 means the system killed the process: almost always no GPU in this runtime (check `!nvidia-smi`) or system RAM exhausted. Finished arms are kept, run the cell again to resume.")
    return json.loads((d / "train_summary.json").read_text())

def train_arms(cfg, prompts, arms, out_root, hf_token=None, isolate=True):
    """arms: {name: dict(df=DataFrame, seed=int, dpo={overrides})} -> {name: adapter_dir}. Skips arms whose train_summary.json exists.
    isolate=True (default): each arm trains in a separate process. isolate=False: in this process (only for a GPU with plenty of memory)."""
    out = {}
    for name, a in arms.items():
        d = Path(out_root) / "adapters" / name; out[name] = str(d)
        if (d / "train_summary.json").exists():
            continue
        c = common.cfg_variant(cfg, dpo=a.get("dpo"))
        if isolate:
            info = _run_worker(c, prompts, a["df"], d, a["seed"], hf_token)
        else:
            info = train_dpo.train_arm(c, prompts, a["df"], d, seed=a["seed"], hf_token=hf_token)
            (d / "train_pairs.csv").write_text(a["df"].to_csv(index=False), encoding="utf8")
        print(name, {k: info[k] for k in ("n_examples", "optimizer_steps", "train_loss")})
    return out

def evaluate_arms(cfg, prompts, adapters, eval_df, contexts, embed, out_dir, run_seeds, include_baseline=True, hf_token=None):
    """Generate with every adapter (+ the baseline) for each run seed and return the standardised frame (columns model, run, query_id, flagged, words, has_zh ...)."""
    os.makedirs(out_dir, exist_ok=True); c = common.cfg_variant(cfg, run_seeds=run_seeds)
    df = generate.generate_all(c, prompts, eval_df, contexts, adapters, embed, out_dir, hf_token, include_baseline=include_baseline)
    df = common.standardize(df); df.to_csv(Path(out_dir) / "responses_standardised.csv", index=False); return df
