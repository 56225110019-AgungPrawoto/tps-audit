#!/usr/bin/env python3
"""CLI for the extension. CPU commands (analysis, sheets, power) run anywhere; GPU commands (x1 x2 x3 x4 x8) need a Colab T4 and were NOT run when this was written.

  python scripts/run_extension.py power  --out OUT [--base-rate .15 --sigma-q .10]
  python scripts/run_extension.py x1-analyze --responses OUT/x1/responses_standardised.csv --out OUT/x1
  python scripts/run_extension.py x5-sheets  --pairs PAIRS.csv --responses RESP.csv --out OUT/x5
  python scripts/run_extension.py x5-analyze --pairs-filled A.csv --pairs-key K.csv --resp-filled B.csv --resp-key K2.csv --out OUT/x5
  python scripts/run_extension.py x6 --eval-csv EVAL.csv --contexts precomputed_contexts.json --responses RESP.csv --out OUT/x6
  python scripts/run_extension.py cleanup --out OUT [--dry-run]     (delete finished arms' checkpoints, frees Drive space)
  python scripts/run_extension.py x1|x2|x3|x4|x8  --out OUT [--hf-token ...]      (GPU)
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from tpsaudit import data_io, evaluate
from tpsaudit.ext import common, variance, human_audit, retrieval_audit, unanswerable

def P(cfg, key): return os.path.join(cfg["paths"]["base_drive"], cfg["paths"][key])

def need(path, what, hint):
    """Fail early with an actionable message instead of a pandas/FileNotFoundError deep in the stack."""
    if not path or str(path).startswith("<") or (not str(path).startswith("http") and not os.path.exists(path)):
        sys.exit(f"\nERROR: {what} not found: {path!r}\n  -> {hint}\n")
    return path

def eval_path(cfg, a):
    return need(a.eval_csv or os.environ.get("EVAL_CSV") or cfg["paths"]["eval_csv"], "evaluation question set (the 200-question CSV of Stage 4)",
                "set EVAL_CSV in the SETTINGS cell at the top of the notebook (or pass --eval-csv)")

def env(cfg, a):
    from tpsaudit import tps
    pairs = data_io.load_stage2_pairs(need(a.pairs or P(cfg, "pairs_csv"), "preference-pairs CSV", "check BASE_DRIVE / PAIRS_CSV in the SETTINGS cell at the top of the notebook (or pass --pairs)"), cfg["data"]["initial_run_n_pairs"])
    ev = data_io.load_eval_csv(eval_path(cfg, a))
    ctx = data_io.load_contexts(need(a.contexts or os.path.join(P(cfg, "eval_out_dir"), "precomputed_contexts.json"), "precomputed_contexts.json (written by Stage 4)",
                                     "check BASE_DRIVE / EVAL_OUT_DIR in the SETTINGS cell at the top of the notebook (or pass --contexts)"))
    assert len(ctx) == len(ev), f"contexts ({len(ctx)}) and evaluation questions ({len(ev)}) differ in length: the evaluation CSV is not the one Stage 4 ran on"
    return pairs, ev, ctx, tps.default_embedder(cfg["scoring"]["embed_model"]), common.load_prompts()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--out", default="EXT_OUT"); ap.add_argument("--config"); ap.add_argument("--settings", default=os.environ.get("EXT_SETTINGS"), help="JSON file written by the notebook settings cell; overrides the yaml defaults"); ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    for k in ("pairs", "eval_csv", "contexts", "responses", "pairs_filled", "pairs_key", "resp_filled", "resp_key"): ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--base-rate", type=float, default=0.15); ap.add_argument("--sigma-q", type=float, default=0.10); ap.add_argument("--n-seeds", type=int); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); cfg = common.load_ext_cfg(a.config, overrides=json.load(open(a.settings)) if a.settings else None); os.makedirs(a.out, exist_ok=True); out = a.out
    if a.cmd == "power":
        g = variance.power_grid(cfg["ext"]["x9_power"], a.base_rate, a.sigma_q); g.to_csv(f"{out}/power_grid.csv", index=False)
        print(g.pivot(index="n_queries", columns="effect_pp", values="power").round(2)); print("minimal n for target power:", variance.minimal_n(g, cfg["ext"]["x9_power"]["target_power"]))
    elif a.cmd == "cleanup":
        from tpsaudit.ext import storage
        rows, total = storage.prune_finished_checkpoints(a.out, dry_run=a.dry_run)
        for pth, b in rows: print(("would delete " if a.dry_run else "deleted ") + pth, f"{b / 2**20:.0f} MB")
        print(f"{'would free' if a.dry_run else 'freed'} {total / 2**30:.2f} GB in {len(rows)} checkpoint folders. On Google Drive: now empty the Drive Trash, deleted files still count against the quota until then.")
    elif a.cmd == "x1-analyze":
        d = pd.read_csv(a.responses); x = cfg["ext"]["x1_seeds"]; res = {"per_model": variance.per_seed_table(d).to_dict("records"), "seed_analysis": variance.seed_analysis(d, n_perm=x["n_perm"], n_boot=x["n_boot"])}
        try: res["variance_components"] = variance.variance_decomposition(d)
        except AssertionError as e: res["variance_components"] = str(e)
        evaluate.save(res, f"{out}/x1_results.json"); print(json.dumps(evaluate.jsonable(res["seed_analysis"]), indent=1))
    elif a.cmd == "x5-sheets":
        x = cfg["ext"]["x5_human_audit"]; pairs = data_io.load_stage2_pairs(a.pairs or P(cfg, "pairs_csv"), cfg["data"]["initial_run_n_pairs"])
        b, k = human_audit.stratified_pairs(pairs, x["n_pairs"], tuple(x["strata"]), x["small_margin_below"], x["seed"]); b.to_csv(f"{out}/sheet_pairs_BLIND.csv", index=False); k.to_csv(f"{out}/key_pairs_SECRET.csv", index=False)
        r = pd.read_csv(a.responses) if a.responses else evaluate.finish(evaluate.standardize_existing(data_io.load_existing_runs(P(cfg, "eval_out_dir"))))   # default: the ORIGINAL baseline vs DPO runs
        b2, k2 = human_audit.stratified_responses(r, n=x["n_responses"], seed=x["seed"], models=["baseline", "dpo_orig"] if "dpo_orig" in set(r.model) else None); b2.to_csv(f"{out}/sheet_responses_BLIND.csv", index=False); k2.to_csv(f"{out}/key_responses_SECRET.csv", index=False)
        print("Give raters ONLY the *_BLIND.csv files (see docs/ANNOTATION_GUIDE.md). Keep the *_SECRET.csv files until both raters are done.")
    elif a.cmd == "x5-analyze":
        res = {}
        if a.pairs_filled: res["pairs"] = human_audit.agreement_pairs(pd.read_csv(a.pairs_filled), pd.read_csv(a.pairs_key))
        if a.resp_filled: res["flag_validity"] = human_audit.flag_validity(pd.read_csv(a.resp_filled), pd.read_csv(a.resp_key))
        evaluate.save(res, f"{out}/x5_results.json"); print(json.dumps(evaluate.jsonable(res), indent=1)[:3000])
    elif a.cmd == "x6":
        ev = data_io.load_eval_csv(eval_path(cfg, a)); ctx = data_io.load_contexts(need(a.contexts or os.path.join(P(cfg, "eval_out_dir"), "precomputed_contexts.json"), "precomputed_contexts.json", "check BASE_DRIVE / EVAL_OUT_DIR in the SETTINGS cell")); ks = cfg["ext"]["x6_retrieval"]["ks"]
        h = retrieval_audit.retrieval_hits(ev, ctx, ks); h = h.merge(retrieval_audit.reference_coverage(ev, ctx, 3), on="query_id"); h.to_csv(f"{out}/retrieval_hits.csv", index=False)
        print(h[[c for c in h.columns if "hit@" in c]].mean().round(3))
        if a.responses:
            r = pd.read_csv(a.responses); t, s = retrieval_audit.flag_by_retrieval(r, h); t.to_csv(f"{out}/flag_by_retrieval.csv", index=False); print(s.round(1)); print(retrieval_audit.counterfactual_floor(r, h))
    elif a.cmd in ("x1", "x2", "x3", "x4", "x8"):
        from tpsaudit.train_dpo import require_cuda; print("GPU:", require_cuda())      # fail in seconds, not after a model download
        pairs, ev, ctx, embed, prompts = env(cfg, a); root = os.path.join(P(cfg, "ext_run_dir"), a.cmd); os.makedirs(root, exist_ok=True)
        if a.cmd == "x1":
            from transformers import AutoTokenizer; from tpsaudit.ext import seeds
            tok = AutoTokenizer.from_pretrained(cfg["training"]["base_model"], token=a.hf_token); df, res = seeds.run_x1(cfg, prompts, pairs, ev, ctx, embed, tok, root, a.hf_token, a.n_seeds)
            df.to_csv(f"{root}/responses_standardised.csv", index=False); evaluate.save(res, f"{root}/x1_results.json")
        elif a.cmd == "x3":
            from tpsaudit.ext import fulldata; df, res = fulldata.run_x3(cfg, prompts, pairs, ev, ctx, embed, root, a.hf_token); evaluate.save(res, f"{root}/x3_results.json")
        elif a.cmd == "x4":
            from tpsaudit.ext import drift, fulldata; from tpsaudit import audit
            pool = audit.repair(pairs, "chosen_or_rejected", True); df, t = drift.run_x4(cfg, prompts, pool, ev, ctx, embed, root, a.hf_token); t.to_csv(f"{root}/drift_table.csv", index=False); print(t)
        elif a.cmd == "x2":
            from transformers import AutoTokenizer; from tpsaudit.ext import matched_pairs, runner, hf_sampling, seeds
            from tpsaudit import generate; x = cfg["ext"]["x2_matched"]; tok = AutoTokenizer.from_pretrained(cfg["training"]["base_model"], token=a.hf_token)
            m0, how = runner.original_training_set(cfg, pairs, prompts, tok); model, tk = generate.load_base_with_adapters(cfg["training"]["base_model"], {}, a.hf_token)
            cand = matched_pairs.generate_candidates(model, tk, pairs, prompts, embed, x, f"{root}/candidates.csv"); del model
            frames, rep = matched_pairs.arm_frames(m0, cand, x, cfg["ext"]["n_train"], x["seed"]); evaluate.save(rep, f"{root}/yield_report.json"); print(rep)
            arms = {n: dict(df=f, seed=x["seed"]) for n, f in frames.items() if len(f) >= 30}
            ad = runner.train_arms(cfg, prompts, arms, root, a.hf_token); df = runner.evaluate_arms(cfg, prompts, ad, ev, ctx, embed, f"{root}/gen", cfg["evaluation"]["run_seeds"], True, a.hf_token)
        elif a.cmd == "x8":
            from tpsaudit import generate; x = cfg["ext"]["x8_unanswerable"]; un, uc = unanswerable.build_unanswerable(ev, ctx, embed, x["max_cosine"], x["seed"]); un.to_csv(f"{root}/unanswerable_set.csv", index=False)
            print(len(un), "unanswerable items; REVIEW", f"{root}/unanswerable_review.csv", "by hand"); unanswerable.report_sample(un, ev, 30).to_csv(f"{root}/unanswerable_review.csv", index=False)
            adapters = {"dpo": P(cfg, "adapter_orig")}; model, tok = generate.load_base_with_adapters(cfg["training"]["base_model"], adapters, a.hf_token); rows = []
            for arm in ("baseline", "dpo"):
                if arm == "baseline":
                    with model.disable_adapter(): rows += unanswerable.generate_unanswerable(model, tok, un, uc, prompts, embed, arm, ckpt=f"{root}/un_{arm}.json")
                else: model.set_adapter("dpo"); rows += unanswerable.generate_unanswerable(model, tok, un, uc, prompts, embed, arm, ckpt=f"{root}/un_{arm}.json")
            un_r = common.standardize(pd.DataFrame(rows)); un_r.to_csv(f"{root}/unanswerable_responses.csv", index=False)
            if a.responses: print(unanswerable.abstention_metrics(pd.read_csv(a.responses), un_r))
    else: ap.error("unknown command")

if __name__ == "__main__": main()
