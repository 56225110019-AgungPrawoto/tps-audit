"""LoRA-DPO training = Stage 3 notebook, parametrised. Every value comes from configs/default.yaml (copied from Stage 3).
Differences from the original, all listed in docs/DEVIATIONS.md: explicit `seed`, one output dir per arm, checkpoints every 10 steps (resumable)."""
import gc, json, os, shutil
from pathlib import Path
import pandas as pd

def prepare_training_frame(df):
    """Stage 3 load_dpo_csv(): strip the four columns and drop rows with an empty field."""
    d = df.copy()
    for c in ("context", "question", "chosen", "rejected"):
        d[c] = d[c].astype(str).str.strip()
    return d[(d.context != "") & (d.question != "") & (d.chosen != "") & (d.rejected != "")].reset_index(drop=True)

def to_trl_conversational(row, prompts):
    """Stage 3 to_trl_conversational(): the SAME grounded prompt is used for chosen AND rejected."""
    user = prompts["stage3_user"].format(context=row["context"], query=row["question"])
    return {"prompt": [{"role": "system", "content": prompts["stage3_system"]}, {"role": "user", "content": user}],
            "chosen": [{"role": "assistant", "content": row["chosen"]}], "rejected": [{"role": "assistant", "content": row["rejected"]}]}

def expected_steps(n, per_device_batch, grad_accum, epochs=1):
    import math
    return math.ceil(n / (per_device_batch * grad_accum)) * epochs

WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin", "model.safetensors", "pytorch_model.bin")

def valid_checkpoints(out):
    """Checkpoint dirs of an arm, newest first, that look complete (trainer_state.json + adapter weights + optimizer state).
    A dropped Colab/Drive session can leave a half-written folder; the Trainer then raises "Can't find a valid checkpoint"."""
    good, bad = [], []
    for c in sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True):
        ok = (c / "trainer_state.json").is_file() and any((c / w).is_file() for w in WEIGHT_FILES) and (c / "optimizer.pt").is_file()
        (good if ok else bad).append(c)
    for c in bad:
        print(f"[resume] ignoring incomplete checkpoint {c.name}: files = {sorted(f.name for f in c.iterdir())}")
    return good

def require_cuda():
    """Stop early, with a readable message, when the runtime has no GPU. Without it a 7B model is loaded onto the CPU and the process is killed
    by the system (exit code -9 = out of RAM) after several minutes."""
    try:
        import torch
    except ImportError:
        raise RuntimeError("PyTorch is not installed.")
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU is visible to PyTorch. In Colab: Runtime > Change runtime type > T4 GPU, then Runtime > Restart session and run all cells again "
                           "(free-tier GPU quota can run out after many hours: check with `!nvidia-smi`; if it fails, wait for the quota to reset or use another account).")
    return torch.cuda.get_device_name(0)

def release_gpu():
    """Free GPU memory held by finished models: collect reference cycles first (trainer <-> model <-> accelerator), then empty the CUDA cache.
    Returns the GPU memory (GiB) still allocated by PyTorch, or 0.0 without CUDA."""
    gc.collect()
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.ipc_collect(); gc.collect(); torch.cuda.empty_cache()
        return torch.cuda.memory_allocated() / 2**30
    except ImportError:
        return 0.0

def train_arm(cfg, prompts, train_df, out_dir, seed=42, hf_token=None, max_leftover_gib=1.0):
    """Train one arm. GPU memory is released before and after: a 7B model in 4-bit leaves ~5 GiB, and the next arm's fp32 upcast
    (prepare_model_for_kbit_training) needs ~2 GiB more on a 15 GiB T4, so a leak makes the SECOND arm run out of memory."""
    require_cuda()
    left = release_gpu()
    if left > max_leftover_gib:
        raise RuntimeError(f"{left:.1f} GiB of GPU memory is still allocated before training (another model in this process?). "
                           "Restart the runtime (Runtime > Restart session) and run the cell again; finished arms are skipped.")
    try:
        return _train_arm(cfg, prompts, train_df, out_dir, seed, hf_token)
    finally:
        release_gpu()

def _train_arm(cfg, prompts, train_df, out_dir, seed=42, hf_token=None):
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import DPOConfig, DPOTrainer
    from .ext import storage
    t = cfg["training"]; d = t["dpo"]; lc = t["lora"]; out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ck = t.get("checkpoint", {}) or {}; ck_root = ck.get("dir", "/content/ckpt" if os.path.isdir("/content") else "")
    work = storage.ckpt_work_dir(ck_root, out) if ck_root else out      # checkpoints on the LOCAL disk (not Google Drive); only the final adapter goes to `out`
    work.mkdir(parents=True, exist_ok=True)
    df = prepare_training_frame(train_df)
    ds = Dataset.from_list([to_trl_conversational(r, prompts) for r in df.to_dict("records")])
    # GPU without native bf16 (Colab T4, compute capability 7.5): use fp16 instead and turn off the TRL kernel path that needs capability >= 8.0.
    # The original run used bf16 (Stage 3); this fallback is listed in docs/DEVIATIONS.md.
    bf16_ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    if not bf16_ok:
        try:
            import trl.kernels.chunked_logprob as _k; _k._MM_OUT_DTYPE = False
        except Exception:
            pass
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(t["base_model"], token=hf_token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(t["base_model"], quantization_config=bnb, device_map="auto", token=hf_token, low_cpu_mem_usage=True, torch_dtype=dtype)   # explicit: newer transformers default to the checkpoint dtype (bf16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], target_modules=lc["target_modules"], bias=lc["bias"], task_type="CAUSAL_LM")
    base = dict(output_dir=str(work), beta=d["beta"], learning_rate=d["learning_rate"], per_device_train_batch_size=d["per_device_batch"],
                gradient_accumulation_steps=d["grad_accum"], num_train_epochs=d["epochs"], optim=d["optimizer"], lr_scheduler_type=d["lr_scheduler"],
                max_length=d["max_length"], bf16=bf16_ok, fp16=not bf16_ok, gradient_checkpointing=True,
                logging_steps=5, save_strategy="steps", save_steps=int(ck.get("every", 10)), save_total_limit=int(ck.get("keep", 1)), report_to="none", seed=seed)   # checkpoints so a dropped Colab session can resume
    try:
        args = DPOConfig(warmup_ratio=d["warmup_ratio"], **base)        # older transformers (used in the original run, deprecated there)
    except TypeError:
        args = DPOConfig(warmup_steps=d["warmup_ratio"], **base)        # newer transformers: a float < 1 is read as a ratio of total steps
    kw = dict(model=model, args=args, train_dataset=ds, peft_config=lora)     # no ref_model: reference = adapter disabled
    try:
        trainer = DPOTrainer(tokenizer=tok, **kw)
    except TypeError:
        trainer = DPOTrainer(processing_class=tok, **kw)
    if not bf16_ok:      # fp16 GradScaler cannot unscale bf16/fp16 gradients: keep every trainable (LoRA) parameter in fp32
        for prm in trainer.model.parameters():
            if prm.requires_grad and prm.dtype != torch.float32:
                prm.data = prm.data.float()
    res = None; resumed_from = None
    for c in valid_checkpoints(work) + (valid_checkpoints(out) if work != out else []) + [None]:          # newest valid checkpoint first; last resort = train from step 0
        try:
            print("[resume] from", c.name if c else "scratch (no usable checkpoint)")
            res = trainer.train(resume_from_checkpoint=str(c) if c else None); resumed_from = c.name if c else None; break
        except ValueError as e:
            if c is None or "valid checkpoint" not in str(e):
                raise
            print(f"[resume] {c.name} could not be loaded ({e}); trying the previous one")
    trainer.save_model(str(out)); tok.save_pretrained(str(out))
    info = {"n_examples": len(ds), "optimizer_steps": int(trainer.state.global_step), "expected_steps": expected_steps(len(ds), d["per_device_batch"], d["grad_accum"], d["epochs"]),
            "train_loss": float(res.training_loss), "resumed_from": resumed_from,
            "logged_loss_mean": float(sum(h["loss"] for h in trainer.state.log_history if "loss" in h) / max(1, sum(1 for h in trainer.state.log_history if "loss" in h))),
            "effective_batch_size": d["per_device_batch"] * d["grad_accum"], "seed": seed,
            "log_history": trainer.state.log_history}
    (out / "train_summary.json").write_text(json.dumps(info, indent=2))
    try:
        trainer.accelerator.free_memory()      # drops the references the accelerator keeps to model, optimizer and scheduler
    except Exception:
        pass
    for c in list(out.glob("checkpoint-*")) + ([work] if work != out else []):      # checkpoints are only needed to resume: drop them once the adapter is saved
        shutil.rmtree(c, ignore_errors=True)
    trainer.model = None; trainer.model_wrapped = None; trainer.optimizer = None; trainer.lr_scheduler = None
    del trainer, model, kw, args, res            # `kw` held a second reference to the model: the original leak
    return info
