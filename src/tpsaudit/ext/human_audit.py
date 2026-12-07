"""X5: human validation of (a) the 693 preference labels and (b) the Stage-4 hallucination flag. Builds blinded sheets, then analyses the filled sheets. CPU only."""
import numpy as np, pandas as pd
from .. import analyses, audit

PAIR_COLS = ["A_factual_support_1to5", "B_factual_support_1to5", "A_language_ok_Y_N", "B_language_ok_Y_N", "preferred_A_or_B_or_tie"]
RESP_COLS = ["hallucination_Y_N", "supported_by_context_1to5", "answers_question_Y_N", "language_ok_Y_N", "note"]

def stratified_pairs(pairs, n=60, strata=("small_margin", "long_chosen", "high_scoring_rejected", "random"), small_margin_below=0.20, seed=7):
    """Draw n/len(strata) pairs per stratum without replacement across strata. Strata target the places where the TPS label is most likely to be wrong."""
    rng = np.random.default_rng(seed); k = n // len(strata); d = pairs.copy()
    d["cw"] = d.chosen.map(audit.words); d["rw"] = d.rejected.map(audit.words); taken = set(); parts = []
    masks = {"small_margin": d.margin < small_margin_below, "long_chosen": d.cw > 1.5 * d.rw, "high_scoring_rejected": d.rej_tps >= 0.50,
             "random": pd.Series(True, index=d.index)}
    for s in strata:
        pool = d[masks[s] & ~d.pair_id.isin(taken)]
        pick = pool.sample(min(k, len(pool)), random_state=int(rng.integers(1e9)))
        taken |= set(pick.pair_id); parts.append(pick.assign(stratum=s))
    s = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    flip = rng.random(len(s)) < 0.5
    s["answer_A"] = np.where(flip, s.rejected, s.chosen); s["answer_B"] = np.where(flip, s.chosen, s.rejected); s["chosen_is"] = np.where(flip, "B", "A")
    blind = s[["pair_id", "question", "context", "answer_A", "answer_B"]].copy()
    for c in PAIR_COLS:
        blind[c] = ""
    return blind, s[["pair_id", "stratum", "margin", "chosen_is"]]

def stratified_responses(resp, flag_col="flagged", n=120, seed=7, models=None):
    """resp: rows with query_id, model, response, flagged. n/4 per cell (model x flagged); flagged and unflagged are both needed to estimate sensitivity AND specificity.
    The sheet shows the response only (no model name, no flag, no score)."""
    rng = np.random.default_rng(seed); models = models or sorted(resp.model.unique())[:2]
    cells = [(m, f) for m in models for f in (1, 0)]; k = n // len(cells); parts = []
    for m, f in cells:
        pool = resp[(resp.model == m) & (resp[flag_col] == f)]
        parts.append(pool.sample(min(k, len(pool)), random_state=int(rng.integers(1e9))))
    s = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    s.insert(0, "item_id", [f"R{i:03d}" for i in range(len(s))])
    blind = s[["item_id", "query_id", "response"]].copy()
    for c in RESP_COLS:
        blind[c] = ""
    return blind, s[["item_id", "model", flag_col, "run"]]

def agreement_pairs(filled, key):
    """filled: sheet with rater1/rater2 columns `preferred_A_or_B_or_tie_r1/_r2` (A|B|tie) or the single column of one rater. Returns overall and per-stratum
    confirmation of the TPS label (human prefers the chosen side), Wilson 95% interval, Cohen's kappa between raters."""
    m = filled.merge(key, on="pair_id")
    def conf(col):
        pref = m[col].astype(str).str.upper().str.strip(); return np.where(pref.isin(["A", "B"]), (pref == m.chosen_is).astype(float), np.nan)
    out = {}
    cols = [c for c in m.columns if c.startswith("preferred_A_or_B_or_tie")]
    for c in cols:
        v = conf(c); ok = ~np.isnan(v); k = int(v[ok].sum()); n = int(ok.sum()); lo, hi = analyses.wilson(k, n)
        out[c] = {"n": n, "confirmed": k, "confirmed_%": 100 * k / max(n, 1), "wilson95_%": (100 * lo, 100 * hi), "ties": int((~ok).sum())}
        out[c]["by_stratum_%"] = pd.Series(v[ok]).groupby(m.stratum[ok].values).mean().mul(100).round(1).to_dict()
    if len(cols) == 2:
        a, b = m[cols[0]].astype(str).str.upper(), m[cols[1]].astype(str).str.upper(); out["cohen_kappa"] = float(analyses.kappa(a, b))
    return out

def flag_validity(filled, key, human_col="hallucination_Y_N", flag_col="flagged"):
    """Operating characteristics of the automatic flag against the human label, overall and per model.
    sensitivity = P(flag | human says hallucination); specificity = P(no flag | human says OK); precision = P(hallucination | flag)."""
    m = filled.merge(key, on="item_id"); h = m[human_col].astype(str).str.upper().str.startswith("Y").astype(int); f = m[flag_col].astype(int)
    def rates(mask):
        tp = int(((f == 1) & (h == 1) & mask).sum()); fp = int(((f == 1) & (h == 0) & mask).sum()); fn = int(((f == 0) & (h == 1) & mask).sum()); tn = int(((f == 0) & (h == 0) & mask).sum())
        sens = tp / (tp + fn) if tp + fn else float("nan"); spec = tn / (tn + fp) if tn + fp else float("nan"); prec = tp / (tp + fp) if tp + fp else float("nan")
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "sensitivity": sens, "specificity": spec, "precision": prec,
                "sensitivity_wilson95": analyses.wilson(tp, tp + fn), "specificity_wilson95": analyses.wilson(tn, tn + fp)}
    out = {"all": rates(pd.Series(True, index=m.index))}
    for mod in m.model.unique():
        out[mod] = rates(m.model == mod)
    out["kappa_flag_vs_human"] = float(analyses.kappa(f.values, h.values))
    # does the flag work equally well for baseline and DPO? (fairness of the comparison): human hallucination rate per cell
    out["human_hallucination_rate_by_model_flag"] = m.assign(h=h).groupby(["model", flag_col]).h.agg(["mean", "size"]).round(3).reset_index().to_dict("records")
    return out

def reweighted_human_rate(filled, key, resp_totals, human_col="hallucination_Y_N", flag_col="flagged"):
    """Population estimate of the human-judged hallucination rate per model from the cell sample: rate_cell weighted by the cell's share in the full run.
    resp_totals: {(model, flag): n_responses_in_full_run}."""
    m = filled.merge(key, on="item_id"); m["h"] = m[human_col].astype(str).str.upper().str.startswith("Y").astype(int); out = {}
    for mod in m.model.unique():
        num = den = 0
        for f in (0, 1):
            g = m[(m.model == mod) & (m[flag_col] == f)]; w = resp_totals.get((mod, f), 0)
            if len(g):
                num += w * g.h.mean(); den += w
        out[mod] = 100 * num / den if den else float("nan")
    return out
