"""DPO fine-tuning of Qwen2.5-1.5B-Instruct on EQ preference pairs.

Designed for Apple Silicon (MPS) but auto-detects CUDA.
LoRA on q_proj + v_proj (the original LoRA paper's recommendation, fits in MPS unified memory).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

from src.data_utils import load_pairs

ROOT = Path(__file__).resolve().parents[1]
TRAIN_JSONL = ROOT / "data" / "train.jsonl"
EVAL_JSONL = ROOT / "data" / "eval.jsonl"
OUT_DIR = ROOT / "checkpoints" / "qwen-eq-dpo"
LOG_CSV = ROOT / "results" / "training_log.csv"

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def detect_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


class CSVLogger(TrainerCallback):
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fields_written = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = {"step": state.global_step, "epoch": state.epoch, **logs}
        write_header = not self.path.exists() or not self._fields_written
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
                self._fields_written = True
            w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--loss_type", default="sigmoid",
                        help="sigmoid | ipo | apo_zero | nca_pair")
    parser.add_argument("--max_len", type=int, default=768)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="Run 2 steps only to verify pipeline")
    args = parser.parse_args()

    device, dtype = detect_device()
    print(f"[device] {device}  dtype={dtype}")
    if LOG_CSV.exists():
        LOG_CSV.unlink()

    train_ds = load_pairs(TRAIN_JSONL)
    eval_ds = load_pairs(EVAL_JSONL)
    print(f"[data] train={len(train_ds)}  eval={len(eval_ds)}")

    eff_batch = 1 * args.grad_accum
    n_steps = max(1, int((len(train_ds) * args.epochs) / eff_batch))
    sec_per_step_estimate = {"cuda": 8, "mps": 35, "cpu": 240}[device]
    print(
        f"[plan] ~{n_steps} optimizer steps, ~{sec_per_step_estimate}s/step on {device}, "
        f"~{n_steps * sec_per_step_estimate / 60:.1f} min wall-clock (estimate, will vary)."
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        attn_implementation="eager",  # MPS doesn't support sdpa for all paths
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = DPOConfig(
        output_dir=str(OUT_DIR),
        num_train_epochs=args.epochs if not args.smoke else 1,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        beta=args.beta,
        loss_type=[args.loss_type],
        max_length=args.max_len,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch",
        bf16=(dtype == torch.bfloat16),
        fp16=False,
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=False,
        seed=42,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT: ref = base model with adapters disabled
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
        callbacks=[CSVLogger(LOG_CSV)],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    print(f"[done] training took {elapsed/60:.1f} min")

    final_dir = OUT_DIR / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"[saved] LoRA adapter -> {final_dir}")


if __name__ == "__main__":
    main()
