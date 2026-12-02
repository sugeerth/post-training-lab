from __future__ import annotations

import re
from typing import Any, Dict

from datasets import Dataset, load_dataset


_SYSTEM = "Solve the math problem. Put your final answer inside \\boxed{...}"
_ANS_RE = re.compile(r"####\s*([\-0-9\.,/]+)")


def _extract_gt(answer: str) -> str:
    m = _ANS_RE.search(answer or "")
    if not m:
        return ""
    return m.group(1).replace(",", "").strip()


def _strip_gt(answer: str) -> str:
    return _ANS_RE.sub("", answer or "").strip()


def load_grpo_gsm8k(cfg: Dict[str, Any]) -> Dataset:
    seed = int(cfg.get("seed", 42))
    tokenizer = cfg.get("tokenizer")

    ds = load_dataset("openai/gsm8k", "main", split="train")

    def _m(ex):
        q = str(ex.get("question", "")).strip()
        a = str(ex.get("answer", ""))
        gt = _extract_gt(a)
        msgs = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": q},
        ]
        if tokenizer is not None:
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"system: {_SYSTEM}\nuser: {q}\nassistant:"
        return {"prompt": prompt, "ground_truth": gt}

    ds = ds.map(_m, remove_columns=ds.column_names)
    ds = ds.filter(lambda ex: bool(ex["ground_truth"]) and bool(ex["prompt"]))
    ds = ds.shuffle(seed=seed)
    return ds
