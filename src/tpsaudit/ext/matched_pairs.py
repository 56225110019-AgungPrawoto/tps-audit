"""X2: which confound in the ORIGINAL pair construction matters? Chosen = grounded answer at T in {0.4, 1.2}; rejected = answer WITHOUT context at T = 1.8.
So chosen/rejected differ in (i) context, (ii) temperature, (iii) length. Arms remove them one at a time. GPU for M1/M2 generation, CPU for the rest.
 M0 original pairs (reference)
 M1 both sides grounded, one temperature, best vs worst TPS among n samples   (removes context + temperature confounds; keeps TPS ranking)
 M2 chosen grounded, rejected UNGROUNDED but at the SAME temperature             (removes temperature confound only)
 M3 original pairs with rejected/chosen word ratio <= max_len_ratio              (removes length confound only)"""
import numpy as np, pandas as pd
from .. import tps, audit
from . import hf_sampling, runner

def build_m3(pairs, max_ratio=2.0):
    cw, rw = pairs.chosen.map(audit.words).clip(lower=1), pairs.rejected.map(audit.words).clip(lower=1)
    return pairs[(rw / cw <= max_ratio) & (cw / rw <= max_ratio)].copy()

def _grounded_msgs(prompts, context, q):
    return [{"role": "system", "content": prompts["stage2_system_chosen"]}, {"role": "user", "content": prompts["stage2_user_with_context"].format(context=context, query=q)}]

def _ungrounded_msgs(prompts, q):
    return [{"role": "system", "content": prompts["stage2_system_rejected"]}, {"role": "user", "content": prompts["stage2_user_no_context"].format(query=q)}]

def generate_candidates(model, tok, pairs, prompts, embed, x, out_csv=None):
    """For each distinct (question, context): n grounded samples and n ungrounded samples at ONE temperature, all scored with tps.compute_sfinal against the context.
    Candidates containing CJK are dropped (counted) so that language is not a confound. Resumable via out_csv."""
    import os
    base = pd.read_csv(out_csv) if out_csv and os.path.exists(out_csv) else pd.DataFrame()
    done = set(base.get("question", []))
    qs = pairs.drop_duplicates("question")[["question", "context"]].head(x["max_questions"]); rows = base.to_dict("records")
    for r in qs.itertuples():
        if r.question in done: continue
        for kind, msgs in (("grounded", _grounded_msgs(prompts, r.context, r.question)), ("ungrounded", _ungrounded_msgs(prompts, r.question))):
            for t in hf_sampling.sample(model, tok, msgs, n=x["n_samples"], temperature=x["sample_temperature"], top_p=x["sample_top_p"], max_new_tokens=x["max_new_tokens"], seed=x["seed"]):
                s = tps.compute_sfinal(t, r.context, r.question, embed)
                rows.append({"question": r.question, "context": r.context, "kind": kind, "text": t, "has_zh": int(audit.has_zh(t)), **s})
        done.add(r.question)
        if out_csv and len(done) % 5 == 0: pd.DataFrame(rows).to_csv(out_csv, index=False)      # checkpoint every 5 questions
    out = pd.DataFrame(rows)
    if out_csv: out.to_csv(out_csv, index=False)
    return out

def pairs_from_candidates(cand, arm, margin_threshold=0.15):
    """M1: chosen = best grounded, rejected = worst grounded. M2: chosen = best grounded, rejected = worst ungrounded (all at one temperature).
    Returns (pairs frame in the standard columns, yield report)."""
    rows = []; n_q = cand.question.nunique(); c = cand[cand.has_zh == 0]
    for q, g in c.groupby("question", sort=False):
        gr = g[g.kind == "grounded"]
        if arm == "M1":
            if len(gr) < 2: continue
            best, worst = gr.loc[gr.s_final.idxmax()], gr.loc[gr.s_final.idxmin()]
        else:
            un = g[g.kind == "ungrounded"]
            if len(gr) < 1 or len(un) < 1: continue
            best, worst = gr.loc[gr.s_final.idxmax()], un.loc[un.s_final.idxmin()]
        m = float(best.s_final - worst.s_final)
        if m >= margin_threshold:
            rows.append({"question": q, "context": best.context, "chosen": best.text, "rejected": worst.text, "margin": m, "chosen_tps": best.s_final, "rej_tps": worst.s_final})
    out = pd.DataFrame(rows)
    return out, {"arm": arm, "questions": int(n_q), "pairs": len(out), "yield_%": 100 * len(out) / max(n_q, 1), "cjk_candidates_dropped": int((cand.has_zh == 1).sum()),
                 "mean_margin": float(out.margin.mean()) if len(out) else float("nan"), "mean_chosen_words": float(out.chosen.map(audit.words).mean()) if len(out) else float("nan"),
                 "mean_rejected_words": float(out.rejected.map(audit.words).mean()) if len(out) else float("nan")}

def arm_frames(pairs_m0, cand, x, n_train=234, seed=42):
    """All four training frames (capped at n_train so arms differ in content, not size). Yield per arm is reported, not tuned."""
    m1, y1 = pairs_from_candidates(cand, "M1", x["margin_threshold"]); m2, y2 = pairs_from_candidates(cand, "M2", x["margin_threshold"])
    m3 = build_m3(pairs_m0, x["max_len_ratio"])
    frames = {"M0": runner.cap(pairs_m0, n_train, seed), "M1": runner.cap(m1, n_train, seed), "M2": runner.cap(m2, n_train, seed), "M3": runner.cap(m3, n_train, seed)}
    return frames, {"M1": y1, "M2": y2, "M3": {"arm": "M3", "pairs_before_cap": len(m3)}, "sizes": {k: len(v) for k, v in frames.items()}}
