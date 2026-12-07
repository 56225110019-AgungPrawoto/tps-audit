"""X1: retrain the ORIGINAL 234-pair arm with several training seeds (the original adapter had no recorded seed) + baseline with more generation seeds.
Answers: how big is the training-seed variance compared with the claimed effect? GPU, hours."""
from . import runner, variance

def run_x1(cfg, prompts, pairs, eval_df, contexts, embed, tok, out_root, hf_token=None, n_seeds=None):
    x = cfg["ext"]["x1_seeds"]; seeds = x["seeds"][:n_seeds] if n_seeds else x["seeds"]
    train_df, how = runner.original_training_set(cfg, pairs, prompts, tok); print("training set:", len(train_df), how)
    arms = {f"s{s}": dict(df=train_df, seed=s) for s in seeds}
    adapters = runner.train_arms(cfg, prompts, arms, out_root, hf_token)
    df_a = runner.evaluate_arms(cfg, prompts, adapters, eval_df, contexts, embed, f"{out_root}/gen_adapters", x["adapter_gen_seeds"], include_baseline=False, hf_token=hf_token)
    df_b = runner.evaluate_arms(cfg, prompts, {}, eval_df, contexts, embed, f"{out_root}/gen_baseline", x["baseline_gen_seeds"], include_baseline=True, hf_token=hf_token)
    df = __import__("pandas").concat([df_b[df_b.model == "baseline"], df_a], ignore_index=True)
    res = {"training_set": how, "n_train": len(train_df), "per_model": variance.per_seed_table(df).to_dict("records"),
           "seed_analysis": variance.seed_analysis(df, n_perm=x["n_perm"], n_boot=x["n_boot"])}
    try:
        res["variance_components"] = variance.variance_decomposition(df)
    except AssertionError as e:      # needs the same runs for every adapter: they are, by construction, unless a run is missing
        res["variance_components"] = str(e)
    return df, res
