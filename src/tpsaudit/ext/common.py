"""Shared helpers of the extension: configuration merge, multiple-comparison corrections, clustered tests, variance components."""
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]

def deep_update(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out

def load_ext_cfg(ext_path=None, base_path=None, overrides=None):
    """configs/default.yaml (what was run) + configs/extension.yaml (pre-specified choices of the extension, key `ext`)."""
    base = yaml.safe_load(open(base_path or ROOT / "configs" / "default.yaml", encoding="utf8"))
    ext = yaml.safe_load(open(ext_path or ROOT / "configs" / "extension.yaml", encoding="utf8"))
    cfg = deep_update(base, ext)
    return deep_update(cfg, overrides) if overrides else cfg   # overrides = the SETTINGS dict of the notebook (wins over both yaml files)

def cfg_variant(cfg, dpo=None, n_runs=None, run_seeds=None):
    """Copy of cfg with training.dpo overrides (learning_rate, beta, max_length, ...) and evaluation runs/seeds replaced."""
    c = copy.deepcopy(cfg)
    if dpo:
        c["training"]["dpo"].update(dpo)
    if run_seeds is not None:
        c["evaluation"]["run_seeds"] = list(run_seeds); c["evaluation"]["n_runs"] = len(run_seeds)
    if n_runs is not None:
        c["evaluation"]["n_runs"] = n_runs
    return c

def load_prompts(path=None):
    return yaml.safe_load(open(path or ROOT / "prompts" / "generation_prompts.yaml", encoding="utf8"))

# ---------------------------------------------------------------- multiple comparisons
def holm(p):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(p, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def benjamini_hochberg(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)[::-1]; adj = np.empty(n); run = 1.0
    for k, i in enumerate(order):
        rank = n - k; run = min(run, p[i] * n / rank); adj[i] = run
    return adj

# ---------------------------------------------------------------- clustered inference
def sign_flip_p(q_diffs, n_perm=20000, seed=0):
    """Two-sided sign-flip permutation p-value for mean(q_diffs)=0; one number per query (query = cluster)."""
    d = np.asarray(q_diffs, float); rng = np.random.default_rng(seed)
    obs = abs(d.sum()); signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    return float((np.sum(np.abs((signs * d).sum(1)) >= obs - 1e-12) + 1) / (n_perm + 1))

def bootstrap_queries(df, stat, n_boot=1000, seed=0, qcol="query_id"):
    """Percentile 95% CI of stat(df_resampled), resampling queries with all their rows (cluster bootstrap)."""
    rng = np.random.default_rng(seed); groups = {q: g for q, g in df.groupby(qcol)}; ids = np.array(list(groups))
    vals = [stat(pd.concat([groups[q] for q in rng.choice(ids, len(ids), replace=True)])) for _ in range(n_boot)]
    return tuple(np.nanpercentile(vals, [2.5, 97.5]).round(4))

def variance_components(df, outcome="flagged", q="query_id", s="seed", r="run"):
    """Method-of-moments ANOVA for a balanced crossed design: query x training seed, with runs as replicates.
    sigma2_run is the residual (sampling noise of one generation); negative estimates are truncated at 0."""
    d = df.copy(); qs = sorted(d[q].unique()); ss = sorted(d[s].unique()); rs = sorted(d[r].unique())
    nq, ns, nr = len(qs), len(ss), len(rs)
    Y = np.full((nq, ns, nr), np.nan)
    qi = {v: i for i, v in enumerate(qs)}; si = {v: i for i, v in enumerate(ss)}; ri = {v: i for i, v in enumerate(rs)}
    for a, b, c, y in zip(d[q], d[s], d[r], d[outcome]):
        Y[qi[a], si[b], ri[c]] = y
    assert not np.isnan(Y).any(), "variance_components needs a balanced design (every query x seed x run)"
    g = Y.mean(); mq = Y.mean((1, 2)); ms = Y.mean((0, 2)); mqs = Y.mean(2)
    ss_q = ns * nr * ((mq - g) ** 2).sum(); ss_s = nq * nr * ((ms - g) ** 2).sum()
    ss_qs = nr * ((mqs - mq[:, None] - ms[None, :] + g) ** 2).sum(); ss_e = ((Y - mqs[:, :, None]) ** 2).sum()
    ms_q = ss_q / max(nq - 1, 1); ms_s = ss_s / max(ns - 1, 1)
    ms_qs = ss_qs / max((nq - 1) * (ns - 1), 1); ms_e = ss_e / max(nq * ns * (nr - 1), 1)
    comp = {"query": max(0.0, (ms_q - ms_qs) / (ns * nr)), "training_seed": max(0.0, (ms_s - ms_qs) / (nq * nr)),
            "query_x_seed": max(0.0, (ms_qs - ms_e) / nr), "run_residual": ms_e}
    tot = sum(comp.values()) or 1.0
    return {"sigma2": comp, "share_%": {k: 100 * v / tot for k, v in comp.items()}, "design": {"queries": nq, "seeds": ns, "runs": nr}}

def standardize(df):
    """generate_all() output -> the columns evaluate.summarize expects (flagged, has_zh, zh_share, words ...)."""
    from .. import evaluate
    d = df.copy()
    d["hallucination_flag"] = d.hallucination_flag.astype(str).str.lower().eq("true")
    d["response"] = d.response.fillna("").astype(str)
    return evaluate.finish(d)
