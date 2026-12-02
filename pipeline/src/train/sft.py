"""SFT training entrypoint."""
import argparse
import os

import torch
from trl import SFTConfig, SFTTrainer

from src.data.sft_mix import load_sft
from src.utils.config import load_config, merge_cli_overrides
from src.utils.model import (
    _use_bf16,
    load_model_for_training,
    save_adapter_and_metrics,
    stopwatch_elapsed,
    stopwatch_start,
)
from src.utils.seed import set_global_seed


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", action="append", default=[])
    return p.parse_args()


def _format_row(example, tokenizer):
    return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}


def main():
    args = _parse_args()
    cfg = merge_cli_overrides(load_config(args.config), args)
    set_global_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    lora_cfg = cfg.get("lora", {})
    opt_cfg = cfg.get("optim", {})
    data_cfg = dict(cfg["dataset"])

    model, tokenizer = load_model_for_training(
        model_name=model_cfg["name"],
        max_seq_length=int(model_cfg.get("max_seq_length", 2048)),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        use_unsloth=bool(model_cfg.get("use_unsloth", True)),
        lora_r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg.get("target_modules"),
        padding_side="right",
    )

    data_cfg["tokenizer"] = tokenizer
    data_cfg["max_seq_length"] = int(model_cfg.get("max_seq_length", 2048))
    data_cfg["seed"] = int(cfg.get("seed", 42))
    train_ds = load_sft(data_cfg)
    train_ds = train_ds.map(lambda ex: _format_row(ex, tokenizer), remove_columns=train_ds.column_names)

    bf16 = _use_bf16()
    fp16 = (not bf16) and torch.cuda.is_available()

    sft_args = SFTConfig(
        output_dir=args.out,
        num_train_epochs=float(opt_cfg.get("epochs", 1)),
        per_device_train_batch_size=int(opt_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(opt_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(opt_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        logging_steps=int(opt_cfg.get("logging_steps", 10)),
        save_strategy="epoch",
        save_total_limit=1,
        bf16=bf16,
        fp16=fp16,
        optim=opt_cfg.get("optim", "adamw_torch"),
        max_seq_length=int(model_cfg.get("max_seq_length", 2048)),
        packing=True,
        dataset_text_field="text",
        report_to="none",
        seed=int(cfg.get("seed", 42)),
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        args=sft_args,
    )

    t0 = stopwatch_start()
    trainer.train()
    elapsed = stopwatch_elapsed(t0)

    save_adapter_and_metrics(
        trainer,
        args.out,
        extra_metrics={"wall_clock_s": elapsed, "cfg": cfg},
    )


if __name__ == "__main__":
    main()
