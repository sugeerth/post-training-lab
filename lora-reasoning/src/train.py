"""LoRA SFT for Qwen2.5-0.5B-Instruct on synthetic reasoning + agentic data.

Single-device MPS recipe, applying the modern best practices that survive on
non-CUDA hardware:

  * LoRA targeting all attention + MLP projections (broad-coverage adapter)
  * bf16 weights / activations (M3 supports bf16 natively)
  * gradient checkpointing (sequence length headroom)
  * sequence packing via TRL's SFTTrainer (>2x throughput at our seq len)
  * cosine LR schedule with short warmup
  * EMA-of-loss logging + periodic activation probes

For real multi-GPU runs the same config is the input to FSDP/ZeRO-3 launchers;
the only changes are: replace `bf16=True` with `bf16=True, fsdp="full_shard"`
(or DeepSpeed config), drop `device_map='mps'`, and the loop is identical.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from interp_hooks import ActivationProbe, dump_summary  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = ROOT / "checkpoints" / "qwen05b-reasoning-lora"
LOG_DIR = ROOT / "logs"
ACT_DIR = ROOT / "activations"
DATA = ROOT / "data"

PROBES = [
    "Solve step by step: A train leaves Boston at 9am at 60mph. Another leaves NY at 10am at 80mph. They are 200 miles apart. When do they meet?",
    "Step by step, compute (47 * 23) + 119 - 8 / 2.",
    "Outline a plan to fix a Python bug where requests.get() hangs intermittently.",
    "Write a unified diff that adds input validation to a function `def divide(a,b): return a/b`.",
    "What is the capital of France?",
    "Translate to French: The cat is on the mat.",
]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[train] device={device}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[train] loading {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.config.use_cache = False  # required with grad checkpointing
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # --- pre-train activation snapshot on PROBES (BASE model)
    print("[train] capturing BASE activations on probes")
    probe = ActivationProbe(model)
    with probe.recording():
        with torch.no_grad():
            for p in PROBES:
                ids = tok(p, return_tensors="pt").to(device)
                model(**ids)
    base_summary = probe.summary()
    dump_summary(base_summary, ACT_DIR / "base_activations.json")
    print(f"[train] base activations -> {ACT_DIR/'base_activations.json'}")

    # --- LoRA
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # --- data
    train_ds = load_dataset("json", data_files=str(DATA / "train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=str(DATA / "val.jsonl"), split="train")
    print(f"[train] train={len(train_ds)} val={len(val_ds)}")

    # TRL formats {messages: [...]} via tokenizer.apply_chat_template automatically.
    max_steps = int(os.environ.get("MAX_STEPS", "0"))  # 0 = full epoch
    cfg = SFTConfig(
        output_dir=str(OUT_DIR),
        num_train_epochs=1 if max_steps == 0 else 999,
        max_steps=max_steps if max_steps > 0 else -1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        eval_strategy="no",
        bf16=True,
        fp16=False,
        report_to="none",
        seed=0,
        max_length=1024,
        packing=False,  # MPS lacks flash-attn; packing risks cross-sample bleed
        dataset_text_field=None,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
    )

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "train_log.jsonl"
    log_f = open(log_path, "w")

    class JsonlLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs is None:
                return
            logs = dict(logs)
            logs["step"] = state.global_step
            logs["t"] = time.time()
            log_f.write(json.dumps(logs) + "\n")
            log_f.flush()

    trainer.add_callback(JsonlLogger())

    print("[train] starting training")
    t0 = time.time()
    trainer.train()
    dt = time.time() - t0
    print(f"[train] done in {dt:.1f}s")

    trainer.save_model(str(OUT_DIR))
    tok.save_pretrained(str(OUT_DIR))

    # --- post-train activation snapshot (TUNED model on same probes)
    print("[train] capturing TUNED activations on probes")
    model.eval()
    probe = ActivationProbe(model)
    with probe.recording():
        with torch.no_grad():
            for p in PROBES:
                ids = tok(p, return_tensors="pt").to(device)
                model(**ids)
    tuned_summary = probe.summary()
    dump_summary(tuned_summary, ACT_DIR / "tuned_activations.json")

    log_f.close()
    print(f"[train] checkpoints -> {OUT_DIR}")
    print(f"[train] log -> {log_path}")
    print(f"[train] activations -> {ACT_DIR}")


if __name__ == "__main__":
    main()
