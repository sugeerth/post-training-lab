"""DPO training entrypoint."""
import argparse

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

from src.data.pref_mix import load_pref
from src.utils.config import load_config, merge_cli_overrides
from src.utils.model import (
    _use_bf16,
    save_adapter_and_metrics,
    stopwatch_elapsed,
    stopwatch_start,
)
from src.utils.seed import set_global_seed


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sft-adapter", required=True)
    p.add_argument("--set", action="append", default=[])
    return p.parse_args()


def _load_base_with_sft_merged(model_name: str, sft_adapter: str, load_in_4bit: bool):
    dtype = torch.bfloat16 if _use_bf16() else torch.float16
    bnb_cfg = None
    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    merged = PeftModel.from_pretrained(base, sft_adapter)
    try:
        merged = merged.merge_and_unload()
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return merged, tok


def main():
    args = _parse_args()
    cfg = merge_cli_overrides(load_config(args.config), args)
    set_global_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    lora_cfg = cfg.get("lora", {})
    opt_cfg = cfg.get("optim", {})
    dpo_cfg = cfg.get("dpo", {})
    data_cfg = dict(cfg["dataset"])

    model, tokenizer = _load_base_with_sft_merged(
        model_name=model_cfg["name"],
        sft_adapter=args.sft_adapter,
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
    )

    peft_cfg = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)

    data_cfg["tokenizer"] = tokenizer
    data_cfg["seed"] = int(cfg.get("seed", 42))
    train_ds = load_pref(data_cfg, length_filter=True)

    bf16 = _use_bf16()
    fp16 = (not bf16) and torch.cuda.is_available()

    dpo_args = DPOConfig(
        output_dir=args.out,
        num_train_epochs=float(opt_cfg.get("epochs", 1)),
        per_device_train_batch_size=int(opt_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(opt_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(opt_cfg.get("learning_rate", 5e-6)),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        logging_steps=int(opt_cfg.get("logging_steps", 10)),
        save_strategy="epoch",
        save_total_limit=1,
        bf16=bf16,
        fp16=fp16,
        optim=opt_cfg.get("optim", "adamw_torch"),
        beta=float(dpo_cfg.get("beta", 0.1)),
        max_length=int(dpo_cfg.get("max_length", 2048)),
        max_prompt_length=int(dpo_cfg.get("max_prompt_length", 1024)),
        loss_type=dpo_cfg.get("loss_type", "sigmoid"),
        report_to="none",
        seed=int(cfg.get("seed", 42)),
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
    )

    t0 = stopwatch_start()
    trainer.train()
    elapsed = stopwatch_elapsed(t0)

    save_adapter_and_metrics(
        trainer,
        args.out,
        extra_metrics={"wall_clock_s": elapsed, "cfg": cfg, "sft_adapter": args.sft_adapter},
    )


if __name__ == "__main__":
    main()
