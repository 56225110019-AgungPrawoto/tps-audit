"""System Usability Scale + task-based UAT scoring (Brooke 1996). CPU only."""
import numpy as np, pandas as pd

def sus_score(items):
    """10 answers 1..5 in questionnaire order. Odd items: x-1, even items: 5-x, sum x 2.5 -> 0..100."""
    a = np.asarray(items, float)
    if a.shape[-1] != 10 or ((a < 1) | (a > 5)).any(): raise ValueError("SUS needs 10 answers in 1..5")
    contrib = np.where(np.arange(10) % 2 == 0, a - 1, 5 - a)
    return contrib.sum(-1) * 2.5

def adjective(score):
    """Bangor et al. (2009) adjective bands (approximate cut-offs; cite when used)."""
    return "worst imaginable" if score < 25 else "poor" if score < 52 else "OK" if score < 73 else "good" if score < 85 else "excellent" if score < 93 else "best imaginable"

def sus_summary(df, item_cols=None, n_boot=2000, seed=0):
    item_cols = item_cols or [f"q{i}" for i in range(1, 11)]; s = np.array([sus_score(r) for r in df[item_cols].values])
    rng = np.random.default_rng(seed); bs = [rng.choice(s, len(s)).mean() for _ in range(n_boot)]
    return {"n": len(s), "mean": float(s.mean()), "sd": float(s.std(ddof=1)) if len(s) > 1 else float("nan"), "median": float(np.median(s)),
            "ci95": tuple(np.percentile(bs, [2.5, 97.5]).round(1)), "band_of_mean": adjective(s.mean()), "above_68_%": float(100 * (s > 68).mean()),
            "scores": s.round(1).tolist()}

def uat_summary(tasks):
    """tasks: DataFrame(participant, task, success 0/1, seconds, correct_answer 0/1/NaN). Success rate and time per task."""
    return tasks.groupby("task").agg(n=("success", "size"), success_pct=("success", lambda x: 100 * x.mean()), median_s=("seconds", "median"),
                                      correct_pct=("correct_answer", lambda x: 100 * x.mean())).round(1).reset_index()
