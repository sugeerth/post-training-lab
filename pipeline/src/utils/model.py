"""Model + tokenizer loading helpers."""
import json
import os
import time
from typing import Optional

import torch


def _gpu_capability() -> float:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        return float(f"{major}.{minor}")
    return 0.0


def _use_bf16() -> bool:
    return _gpu_capability() >= 8.0


def load_model_for_training(
    model_name: str,
    max_seq_length: int,
    load_in_4bit: bool = True,
    use_unsloth: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
    padding_side: str = "right",
):
    target_modules = target_modules or [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    model = None
    tokenizer = None
    using_unsloth = False

    if use_unsloth:
        try:
            from unsloth import FastLanguageModel
            dtype = torch.bfloat16 if _use_bf16() else torch.float16
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=max_seq_length,
                dtype=dtype,
                load_in_4bit=load_in_4bit,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
            using_unsloth = True
        except Exception:
            model, tokenizer = None, None

    if model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        bnb_cfg = None
        if load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if _use_bf16() else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            torch_dtype=torch.bfloat16 if _use_bf16() else torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    model._using_unsloth = using_unsloth
    return model, tokenizer


def save_adapter_and_metrics(trainer, out_dir: str, extra_metrics: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    try:
        trainer.model.save_pretrained(out_dir)
    except Exception:
        trainer.save_model(out_dir)
    try:
        trainer.tokenizer.save_pretrained(out_dir)
    except Exception:
        pass

    loss_history = []
    eval_metrics = {}
    try:
        for rec in trainer.state.log_history:
            if "loss" in rec:
                loss_history.append({"step": rec.get("step"), "loss": rec["loss"]})
            if "eval_loss" in rec:
                eval_metrics[str(rec.get("step", "final"))] = {
                    k: v for k, v in rec.items() if k.startswith("eval_")
                }
    except Exception:
        pass

    payload = {
        "loss_history": loss_history,
        "eval_metrics": eval_metrics,
        "wall_clock_s": extra_metrics.get("wall_clock_s"),
        "cfg": extra_metrics.get("cfg", {}),
    }
    for k, v in extra_metrics.items():
        if k not in payload:
            payload[k] = v

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(payload, f, indent=2, default=str)


def stopwatch_start() -> float:
    return time.time()


def stopwatch_elapsed(start: float) -> float:
    return time.time() - start
