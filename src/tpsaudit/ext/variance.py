"""X1 (seed variance) and X9 (power). CPU only."""
import numpy as np, pandas as pd
from . import common
from .. import analyses

def per_seed_table(df, base="baseline"):
    """df columns: query_id, model (baseline | seed label), run, flagged, words, has_zh. One row per model with flag rate, words, zh count."""
    return (df.groupby("model").agg(n=("flagged", "size"), flag_rate_pct=("flagged", lambda x: 100 * x.mean()), words=("words", "mean"),
                                    zh_n=("has_zh", "sum")).round(2).reset_index())

def seed_analysis(df, base="baseline", n_perm=20000, n_boot=1000, seed=0):
    """Training-seed variance and the seed-robust effect of DPO.
    df: rows for `base` and for >= 2 adapters (one per training seed) over the same queries; `run` = generation replicate.
    Effect = mean over adapters of (flag rate of adapter - flag rate of baseline) per query (query = cluster)."""
    adapters = sorted(set(df.model) - {base})
    d = df.copy()
    qb = d[d.model == base].groupby("query_id").flagged.mean()
    qa = {a: d[d.model == a].groupby("query_id").flagged.mean() for a in adapters}
    common_q = sorted(set(qb.index).intersection(*[set(v.index) for v in qa.values()]))
    diffs_by_seed = {a: (qa[a].loc[common_q] - qb.loc[common_q]).values for a in adapters}
    mean_diff = np.mean([v for v in diffs_by_seed.values()], axis=0)             # per query, averaged over seeds
    rate = {a: 100 * qa[a].loc[common_q].mean() for a in adapters}
    base_rate = 100 * qb.loc[common_q].mean()
    sd_seed = float(np.std(list(rate.values()), ddof=1)) if len(rate) > 1 else float("nan")
    rng = np.random.default_rng(seed); n = len(common_q)
    boots = [100 * mean_diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    out = {"n_queries": n, "baseline_rate_%": base_rate, "adapter_rates_%": rate, "adapter_mean_%": float(np.mean(list(rate.values()))),
           "adapter_sd_between_seeds_pp": sd_seed, "adapter_range_%": (min(rate.values()), max(rate.values())),
           "effect_pp_mean_over_seeds": float(100 * mean_diff.mean()), "effect_ci95_pp": tuple(np.percentile(boots, [2.5, 97.5]).round(2)),
           "p_sign_flip_mean_over_seeds": common.sign_flip_p(mean_diff, n_perm, seed),
           "p_each_seed": {a: common.sign_flip_p(v, n_perm, seed) for a, v in diffs_by_seed.items()},
           "seeds_with_negative_effect": int(sum(v.mean() < 0 for v in diffs_by_seed.values())), "n_seeds": len(adapters)}
    out["p_each_seed_holm"] = dict(zip(out["p_each_seed"], common.holm(list(out["p_each_seed"].values())).round(4)))
    return out

def variance_decomposition(df, adapters_only=True, base="baseline"):
    d = df[df.model != base] if adapters_only else df
    d = d.rename(columns={"model": "seed"})
    return common.variance_components(d, outcome="flagged", q="query_id", s="seed", r="run")

# ------------------------------------------------------------------ X9: power by simulation
def simulate_power(n_queries, effect, base_rate=0.15, sigma_q=0.10, n_runs=3, n_sim=400, n_perm=2000, alpha=0.05, seed=0):
    """Power of the clustered sign-flip test for a reduction `effect` (fractions, 0.03 = 3 points) of the flag rate.
    Per-query flag probability p_q ~ Beta with mean base_rate and sd sigma_q (heterogeneity of query difficulty, the source of clustering);
    each run draws Bernoulli(p_q) for baseline and for DPO (p_q - effect, clipped). The test statistic is the per-query mean difference."""
    rng = np.random.default_rng(seed)
    m = base_rate; v = max(min(sigma_q ** 2, m * (1 - m) * 0.95), 1e-6); k = m * (1 - m) / v - 1
    a, b = m * k, (1 - m) * k; hits = 0
    for _ in range(n_sim):
        pq = rng.beta(a, b, n_queries); p1 = np.clip(pq - effect, 0, 1)
        y0 = rng.binomial(1, pq[:, None], (n_queries, n_runs)); y1 = rng.binomial(1, p1[:, None], (n_queries, n_runs))
        d = y1.mean(1) - y0.mean(1)
        hits += common.sign_flip_p(d, n_perm, int(rng.integers(1e9))) < alpha
    return hits / n_sim

def power_grid(cfg_x9, base_rate=0.15, sigma_q=0.10, n_runs=3, seed=0):
    rows = []
    for n in cfg_x9["n_queries_grid"]:
        for e in cfg_x9["effect_grid"]:
            rows.append({"n_queries": n, "effect_pp": 100 * e, "power": simulate_power(n, e, base_rate, sigma_q, n_runs, cfg_x9["n_sim"], cfg_x9["n_perm"], cfg_x9["alpha"], seed)})
    return pd.DataFrame(rows)

def minimal_n(grid, target=0.80):
    """Smallest n_queries reaching the target power, per effect size (NaN if the grid never reaches it)."""
    out = {}
    for e, g in grid.groupby("effect_pp"):
        ok = g[g.power >= target].n_queries
        out[e] = int(ok.min()) if len(ok) else float("nan")
    return out

def heterogeneity_from_data(df, model, base="baseline"):
    """Estimate sigma_q (sd of per-query flag probability across queries) and the base rate from an existing run, to feed simulate_power."""
    q = df[df.model == base].groupby("query_id").flagged.mean()
    return {"base_rate": float(q.mean()), "sigma_q": float(q.std(ddof=1))}
