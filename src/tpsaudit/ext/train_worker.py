"""Train ONE arm in its own process. Used by runner.train_arms so that every arm starts with an empty GPU: after a 7B 4-bit LoRA run PyTorch still held
about 2 GiB in the parent process (references we could not find), which made the next arm run out of memory on a 15 GiB T4.
Usage: python -m tpsaudit.ext.train_worker job.json   (job.json: cfg, prompts, seed, out_dir; the training pairs are out_dir/train_pairs.csv; token in env HF_TOKEN)"""
import json, os, sys
import pandas as pd

def main(job_path):
    from tpsaudit import train_dpo
    job = json.load(open(job_path, encoding="utf8"))
    df = pd.read_csv(os.path.join(job["out_dir"], "train_pairs.csv"), keep_default_na=False)     # keep empty strings as "" (not NaN) so the empty-field filter still works
    info = train_dpo.train_arm(job["cfg"], job["prompts"], df, job["out_dir"], seed=job["seed"], hf_token=os.environ.get("HF_TOKEN") or None)
    print("worker done:", {k: info[k] for k in ("n_examples", "optimizer_steps", "train_loss")})

if __name__ == "__main__":
    main(sys.argv[1])
