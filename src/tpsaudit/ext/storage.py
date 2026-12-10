"""Disk bookkeeping for Colab + Google Drive. Trainer checkpoints (weights + optimizer, ~0.5 GB each) are the big files; a finished arm only needs
adapter_model.safetensors, adapter_config.json, tokenizer files, train_summary.json and train_pairs.csv (~0.17 GB)."""
import shutil
from pathlib import Path

def dir_size(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())

def prune_finished_checkpoints(root, dry_run=False):
    """Delete checkpoint-* folders inside every arm folder (<root>/**/adapters/<arm>) that already has train_summary.json. Unfinished arms are never touched.
    Returns (list of (path, bytes), total bytes). NOTE: on a mounted Google Drive deleted files go to the Drive Trash, which still counts against the quota until emptied."""
    rows = []
    for summ in Path(root).rglob("train_summary.json"):
        arm = summ.parent
        for c in arm.glob("checkpoint-*"):
            rows.append((str(c), dir_size(c)))
            if not dry_run:
                shutil.rmtree(c, ignore_errors=True)
    return rows, sum(b for _, b in rows)

def ckpt_work_dir(root, out_dir):
    """Local working folder for the checkpoints of one arm: <root>/<path of the arm with / replaced by __>, unique per arm."""
    slug = str(Path(out_dir).resolve()).strip("/").replace("/", "__")
    return Path(root) / slug[-150:]
