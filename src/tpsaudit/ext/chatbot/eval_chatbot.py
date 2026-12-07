"""X7 evaluation: validation/test split, tau selection on validation using an INDEPENDENT label (LLM judge or human), risk-coverage, over-refusal. CPU only."""
import numpy as np, pandas as pd

def split_queries(query_ids, validation_fraction=0.30, seed=2026):
    ids = np.array(sorted(query_ids)); rng = np.random.default_rng(seed); rng.shuffle(ids)
    k = int(round(validation_fraction * len(ids))); return sorted(ids[:k].tolist()), sorted(ids[k:].tolist())

def apply_gate(df, tau_score, tau_grounding=0.20, tau_relevance=0.35):
    """df has score, dim1_relevance, dim2_grounding of the RAW answer. Returns boolean 'shown' (answer kept)."""
    block = (df.score < tau_score) | (df.dim1_relevance < tau_relevance) | (df.dim2_grounding < tau_grounding)
    return ~block

def metrics(df, shown, label_col="halluc"):
    """label_col = 1 if the RAW answer is judged hallucinated/unsupported (judge or human); 0 if fine.
    risk = hallucination rate among shown answers; coverage = share shown; over_refusal = share of GOOD answers that were blocked."""
    h = df[label_col].astype(int).values; s = np.asarray(shown, bool)
    cov = s.mean(); risk = h[s].mean() if s.any() else 0.0; good = h == 0
    return {"coverage": float(cov), "risk_among_shown": float(risk), "over_refusal": float((~s & good).sum() / max(good.sum(), 1)),
            "halluc_blocked_%": float(100 * (~s & (h == 1)).sum() / max((h == 1).sum(), 1)), "n": int(len(df))}

def select_tau(val, grid, label_col="halluc", max_over_refusal=0.10, tau_grounding=0.20, tau_relevance=0.35):
    """Pick tau_score on the VALIDATION split: lowest risk among shown answers subject to over_refusal <= max_over_refusal (ties -> higher coverage).
    If no tau satisfies the constraint the least-over-refusing one is returned and `feasible` is False."""
    rows = []
    for t in grid:
        m = metrics(val, apply_gate(val, t, tau_grounding, tau_relevance), label_col); rows.append({"tau": t, **m})
    tab = pd.DataFrame(rows); ok = tab[tab.over_refusal <= max_over_refusal]
    if len(ok):
        best = ok.sort_values(["risk_among_shown", "coverage"], ascending=[True, False]).iloc[0]; feasible = True
    else:
        best = tab.sort_values("over_refusal").iloc[0]; feasible = False
    return float(best.tau), feasible, tab

def risk_coverage_curve(df, label_col="halluc", score_col="score"):
    """Sort by score (descending) and return risk at each coverage; AURC = mean risk over coverage (lower is better). Threshold-free summary of the TPS as a selective-answering signal."""
    d = df.sort_values(score_col, ascending=False).reset_index(drop=True); h = d[label_col].astype(int).values
    risk = np.cumsum(h) / (np.arange(len(h)) + 1); cov = (np.arange(len(h)) + 1) / len(h)
    return pd.DataFrame({"coverage": cov, "risk": risk}), float(risk.mean())

def auroc(df, label_col="halluc", score_col="score"):
    """P(score of a hallucinated answer < score of a good answer): how well TPS separates them (0.5 = chance). Rank-based, ties count 1/2."""
    h = df[label_col].astype(int).values; s = df[score_col].values
    pos, neg = s[h == 1], s[h == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(((neg[:, None] > pos[None, :]).sum() + 0.5 * (neg[:, None] == pos[None, :]).sum()) / (len(pos) * len(neg)))

def compare_configs(rows, base="C0", label_col="halluc"):
    """rows: per-answer frame (config, query_id, halluc_shown, shown, ...). Paired clustered comparison of every config with C0 on risk-among-all
    (a hallucinated answer that is shown counts 1, blocked or good counts 0): the end-user-visible hallucination rate."""
    from .. import common
    out = {}; piv = rows.assign(vis=lambda d: (d[label_col].astype(int) & d.shown.astype(int))).pivot_table(index="query_id", columns="config", values="vis", aggfunc="mean")
    for c in piv.columns:
        if c == base: continue
        d = (piv[c] - piv[base]).dropna().values
        out[c] = {"visible_halluc_%": float(100 * piv[c].mean()), "base_%": float(100 * piv[base].mean()), "diff_pp": float(100 * d.mean()), "p_sign_flip": common.sign_flip_p(d, 20000, 0)}
    ps = common.holm([v["p_sign_flip"] for v in out.values()]) if out else []
    for (k, v), p in zip(out.items(), ps): v["p_holm"] = float(p)
    return out
