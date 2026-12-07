"""X4: Mandarin/CJK drift as a function of learning rate and beta, and a decoding guard. GPU.
The original recipe (lr 5e-5, beta 0.1) is the most aggressive cell of the grid; if drift disappears at lr <= 1e-5 or beta 0.3 the drift is a hyper-parameter artefact, not a property of DPO."""
import pandas as pd
from .. import audit
from . import runner, hf_sampling, common

def arm_name(lr, beta): return f"lr{lr:g}_b{beta:g}"

def drift_table(df):
    """Per arm: answers with CJK, predominantly-CJK answers, flag rate, mean words (query x run level)."""
    return (df.groupby("model").agg(n=("has_zh", "size"), zh_n=("has_zh", "sum"), zh_pct=("has_zh", lambda x: 100 * x.mean()), predominantly_zh=("zh_share", lambda x: int((x > .5).sum())),
                                    flag_pct=("flagged", lambda x: 100 * x.mean()), words=("words", "mean")).round(2).reset_index())

def run_x4(cfg, prompts, pool_df, eval_df, contexts, embed, out_root, hf_token=None, lrs=None, betas=None):
    x = cfg["ext"]["x4_drift"]; lrs = lrs or x["learning_rates"]; betas = betas or x["betas"]
    arms = {arm_name(lr, b): dict(df=pool_df, seed=x["seed"], dpo={"learning_rate": lr, "beta": b}) for lr in lrs for b in betas}
    adapters = runner.train_arms(cfg, prompts, arms, out_root, hf_token)
    df = runner.evaluate_arms(cfg, prompts, adapters, eval_df, contexts, embed, f"{out_root}/gen", cfg["evaluation"]["run_seeds"], True, hf_token)
    return df, drift_table(df)

def guarded_run(model, tok, eval_df, contexts, prompts, embed, abstain_text, max_retries=2, seed=101):
    """Same prompts/sampling as Stage 4 but with the language guard (hf_sampling.guarded). Returns per-query frame with status ok / retry_ok / abstain."""
    import torch
    from .. import tps, generate
    s = prompts["stage4_sampling"]; bad = hf_sampling.cjk_token_ids(tok); rows = []; torch.manual_seed(seed)
    for i, ex in enumerate(eval_df.itertuples()):
        msgs = generate.build_messages(prompts, contexts[i], ex.prompt)
        t, att, st = hf_sampling.guarded(model, tok, msgs, bad, max_retries, abstain_text, n=1, temperature=s["temperature"], top_p=s["top_p"],
                                         max_new_tokens=s["max_new_tokens"], repetition_penalty=s["repetition_penalty"], input_max_length=s["input_max_length"])
        sc, det = tps.eval_score(t, ex.prompt, contexts[i], embed)
        rows.append({"query_id": ex.query_id, "response": t, "status": st, "attempts": att, "dahl_score": sc, **det, "has_zh": int(audit.has_zh(t))})
    return pd.DataFrame(rows)
