"""Rejection-sampling fine-tuning."""
import argparse
import os

import torch
from datasets import Dataset, load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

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
    p.add_argument("--sft-adapter", required=True)
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--set", action="append", default=[])
    return p.parse_args()


def score_completion(prompt: str, completion: str, no_judge: bool = False) -> float:
    if no_judge:
        return float(len(completion))  # stub: replace with judge call in production
    from src.eval.judge_cache import judge
    return float(judge(prompt=prompt, completion=completion))


def _load_sft_for_generation(model_name: str, sft_adapter: str, load_in_4bit: bool):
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


def _build_prompt_pool(cfg: dict, tokenizer, n_prompts: int, seed: int):
    data_cfg = cfg.get("dataset", {})
    name = data_cfg.get("name", "allenai/tulu-3-sft-mixture")
    split = data_cfg.get("split", "train")
    ds = load_dataset(name, split=split).shuffle(seed=seed)
    prompts = []
    for ex in ds:
        msgs = ex.get("messages") or []
        user_msgs = [m for m in msgs if (m.get("role") or "").lower() == "user"]
        if not user_msgs:
            continue
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msgs[0]["content"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append({"prompt_text": text, "user": user_msgs[0]["content"]})
        if len(prompts) >= n_prompts:
            break
    return prompts


def _generate_completions(model, tokenizer, prompts, k: int, max_new_tokens: int, seed: int):
    model.eval()
    out = []
    device = next(model.parameters()).device
    for i, p in enumerate(prompts):
        inputs = tokenizer(p["prompt_text"], return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                num_return_sequences=k,
                pad_token_id=tokenizer.pad_token_id,
            )
        in_len = inputs["input_ids"].shape[1]
        cands = [tokenizer.decode(g[in_len:], skip_special_tokens=True) for g in gen]
        out.append({"prompt": p, "completions": cands})
    return out


def _select_top1(records, no_judge: bool):
    rows = []
    for r in records:
        scored = [
            (score_completion(r["prompt"]["user"], c, no_judge=no_judge), c)
            for c in r["completions"]
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][1] if scored else ""
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": r["prompt"]["user"]},
                    {"role": "assistant", "content": best},
                ]
            }
        )
    return Dataset.from_list(rows)


def main():
    args = _parse_args()
    cfg = merge_cli_overrides(load_config(args.config), args)
    set_global_seed(int(cfg.get("seed", 42)))

    model_cfg = cfg["model"]
    lora_cfg = cfg.get("lora", {})
    opt_cfg = cfg.get("optim", {})
    rft_cfg = cfg.get("rft", {})

    gen_model, gen_tok = _load_sft_for_generation(
        model_name=model_cfg["name"],
        sft_adapter=args.sft_adapter,
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
    )

    n_prompts = int(rft_cfg.get("n_prompts", 256))
    k = int(rft_cfg.get("k_samples", 8))
    max_new = int(rft_cfg.get("max_new_tokens", 512))
    seed = int(cfg.get("seed", 42))

    prompt_pool = _build_prompt_pool(cfg, gen_tok, n_prompts, seed)
    sampled = _generate_completions(gen_model, gen_tok, prompt_pool, k=k, max_new_tokens=max_new, seed=seed)
    filtered = _select_top1(sampled, no_judge=args.no_judge)

    del gen_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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

    def _fmt(ex):
        return {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)}

    train_ds = filtered.map(_fmt, remove_columns=filtered.column_names)

    bf16 = _use_bf16()
    fp16 = (not bf16) and torch.cuda.is_available()

    sft_args = SFTConfig(
        output_dir=args.out,
        num_train_epochs=float(opt_cfg.get("epochs", 1)),
        per_device_train_batch_size=int(opt_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(opt_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(opt_cfg.get("learning_rate", 2e-5)),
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
        seed=seed,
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
        extra_metrics={
            "wall_clock_s": elapsed,
            "cfg": cfg,
            "n_prompts": n_prompts,
            "k_samples": k,
            "no_judge": bool(args.no_judge),
            "sft_adapter": args.sft_adapter,
        },
    )


if __name__ == "__main__":
    main()
