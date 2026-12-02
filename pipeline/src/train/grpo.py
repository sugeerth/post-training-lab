"""GRPO training on GSM8K with format + exact-match rewards."""
import argparse
import re

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from src.utils.config import load_config, merge_cli_overrides
from src.utils.model import (
    _use_bf16,
    save_adapter_and_metrics,
    stopwatch_elapsed,
    stopwatch_start,
)
from src.utils.seed import set_global_seed


_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,\.]*)")


def extract_gsm8k_answer(solution: str) -> str:
    m = _HASH_RE.search(solution or "")
    if not m:
        return ""
    return m.group(1).replace(",", "").strip()


def _extract_pred(completion: str) -> str:
    m = _BOXED_RE.search(completion or "")
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", completion or "")
    return nums[-1] if nums else ""


def _completion_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict):
        return c[-1].get("content", "")
    return str(c)


def format_reward(prompts=None, completions=None, **kwargs):
    out = []
    for c in completions or []:
        txt = _completion_text(c)
        out.append(1.0 if _BOXED_RE.search(txt) else 0.0)
    return out


def answer_reward(prompts=None, completions=None, ground_truth=None, **kwargs):
    out = []
    gts = ground_truth or kwargs.get("ground_truth") or []
    for c, gt in zip(completions or [], gts):
        txt = _completion_text(c)
        pred = _extract_pred(txt)
        try:
            ok = float(pred) == float(gt)
        except Exception:
            ok = pred.strip() == str(gt).strip()
        out.append(1.0 if ok else 0.0)
    return out


def _load_model(model_name: str, sft_adapter, load_in_4bit: bool):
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
    if sft_adapter:
        base = PeftModel.from_pretrained(base, sft_adapter)
        try:
            base = base.merge_and_unload()
        except Exception:
            pass
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return base, tok


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sft-adapter", default=None)
    p.add_argument("--set", action="append", default=[])
    return p.parse_args()


def main():
    args = _parse_args()
    cfg = merge_cli_overrides(load_config(args.config), args)
    set_global_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    lora_cfg = cfg.get("lora", {})
    opt_cfg = cfg.get("optim", {})
    grpo_cfg = cfg.get("grpo", {})
    data_cfg = cfg.get("dataset", {})

    model, tokenizer = _load_model(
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

    ds_name = data_cfg.get("name", "openai/gsm8k")
    ds_config = data_cfg.get("config", "main")
    split = data_cfg.get("split", "train")
    n_rows = data_cfg.get("n_rows")
    seed = int(cfg.get("seed", 42))

    ds = load_dataset(ds_name, ds_config, split=split).shuffle(seed=seed)
    if n_rows:
        ds = ds.select(range(min(int(n_rows), len(ds))))

    def _map(ex):
        return {
            "prompt": [{"role": "user", "content": ex["question"]}],
            "ground_truth": extract_gsm8k_answer(ex["answer"]),
        }

    ds = ds.map(_map, remove_columns=ds.column_names)

    bf16 = _use_bf16()
    fp16 = (not bf16) and torch.cuda.is_available()

    grpo_args = GRPOConfig(
        output_dir=args.out,
        num_train_epochs=float(opt_cfg.get("epochs", 1)),
        per_device_train_batch_size=int(grpo_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(grpo_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(grpo_cfg.get("learning_rate", 1e-6)),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=int(opt_cfg.get("logging_steps", 10)),
        save_strategy="epoch",
        save_total_limit=1,
        bf16=bf16,
        fp16=fp16,
        num_generations=int(grpo_cfg.get("num_generations", 8)),
        max_completion_length=int(grpo_cfg.get("max_completion_length", 512)),
        max_prompt_length=int(grpo_cfg.get("max_prompt_length", 512)),
        beta=float(grpo_cfg.get("beta", 0.04)),
        report_to="none",
        seed=seed,
    )

    reward_funcs = [format_reward, answer_reward]
    reward_weights = grpo_cfg.get("reward_weights", [0.1, 1.0])
    try:
        grpo_args.reward_weights = list(reward_weights)
    except Exception:
        pass

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=ds,
        tokenizer=tokenizer,
    )

    t0 = stopwatch_start()
    trainer.train()
    elapsed = stopwatch_elapsed(t0)

    save_adapter_and_metrics(
        trainer,
        args.out,
        extra_metrics={
            "wall_clock_s": elapsed,
            "cfg": cfg,
            "reward_weights": reward_weights,
        },
    )


if __name__ == "__main__":
    main()
