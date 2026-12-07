"""X3: use ALL pairs. The original run trained on 234 of 693 (the rest were dropped by max_length=1024), so conclusions about 'DPO on the dataset' were about a filtered subset.
 F_all      all pairs, max_length 2048
 F_clean    audit.repair (no CJK on either side, repeated questions removed)
 F_lenmatch F_clean with chosen/rejected word ratio within max_len_ratio
 F_rand234  random 234 of F_clean (size-matched to the original)"""
from . import runner, matched_pairs, common
from .. import audit

def arm_frames(pairs, x, n_train=234):
    clean = audit.repair(pairs, "chosen_or_rejected", True)
    return {"F_all": pairs, "F_clean": clean, "F_lenmatch": matched_pairs.build_m3(clean, x["max_len_ratio"]), "F_rand234": runner.cap(clean, n_train, x["seed"])}

def run_x3(cfg, prompts, pairs, eval_df, contexts, embed, out_root, hf_token=None, arms_to_run=None):
    x = cfg["ext"]["x3_fulldata"]; frames = arm_frames(pairs, x, cfg["ext"]["n_train"])
    names = arms_to_run or x["arms"]
    arms = {n: dict(df=frames[n], seed=x["seed"], dpo={"max_length": x["max_length"]}) for n in names}
    adapters = runner.train_arms(cfg, prompts, arms, out_root, hf_token)
    df = runner.evaluate_arms(cfg, prompts, adapters, eval_df, contexts, embed, f"{out_root}/gen", cfg["evaluation"]["run_seeds"], True, hf_token)
    return df, {"sizes": {n: len(frames[n]) for n in names}}
