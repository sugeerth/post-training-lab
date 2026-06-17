"""Generic generation runner for evaluation.

Loads a HF causal LM (optionally with a PEFT adapter on top of a base) and
produces completions for a list of prompts. Writes JSONL output with
{prompt, completion, n_tokens, latency_ms}.

Decoding defaults to deterministic greedy (do_sample=False, temperature=0.0,
max_new_tokens=512); override for stochastic benchmarks (e.g. MT-Bench).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "runner requires `torch`. Install the appropriate build for your hardware."
    ) from e

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "runner requires `transformers`. Install with `pip install transformers==4.46.3`."
    ) from e


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pick_dtype(device: str) -> "torch.dtype":
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class LoadedModel:
    model: "AutoModelForCausalLM"
    tokenizer: "AutoTokenizer"
    device: str


def load_model(model_name_or_path: str, *, adapter: str | None = None,
               device: str | None = None) -> LoadedModel:
    """Load a base model and optionally a PEFT adapter."""
    device = device or _pick_device()
    dtype = _pick_dtype(device)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=False,
    )

    if adapter:
        try:
            from peft import PeftModel  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Loading a PEFT adapter requires `peft`. "
                "Install with `pip install peft==0.13.2`."
            ) from e
        model = PeftModel.from_pretrained(model, adapter)

    model.to(device)
    model.eval()
    return LoadedModel(model=model, tokenizer=tokenizer, device=device)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _format_chat(tokenizer, prompt: str) -> str:
    """Apply the chat template if available; else return the prompt verbatim."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def generate_one(loaded: LoadedModel, prompt: str, *,
                 max_new_tokens: int = 512,
                 do_sample: bool = False,
                 temperature: float = 0.0,
                 top_p: float = 1.0,
                 use_chat_template: bool = True) -> dict:
    """Generate a single completion. Returns the JSONL row dict."""
    tokenizer = loaded.tokenizer
    model = loaded.model

    text_in = _format_chat(tokenizer, prompt) if use_chat_template else prompt
    inputs = tokenizer(text_in, return_tensors="pt").to(loaded.device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        # Greedy: do not set temperature (HF warns when do_sample=False).
        pass

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    t1 = time.perf_counter()

    new_tokens = out[0, input_len:]
    completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "completion": completion,
        "n_tokens": int(new_tokens.shape[0]),
        "latency_ms": int((t1 - t0) * 1000),
    }


def generate_many(loaded: LoadedModel, prompts: Iterable[str], **gen_kwargs) -> list[dict]:
    return [generate_one(loaded, p, **gen_kwargs) for p in prompts]


def write_jsonl(rows: Iterable[dict], path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _read_prompts(path: str) -> list[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix == ".jsonl":
        prompts = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompts.append(row.get("prompt") or row.get("instruction") or row["text"])
        return prompts
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generic generation runner")
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--peft-adapter", default=None, help="Optional PEFT adapter path")
    ap.add_argument("--prompts", required=True, help="JSONL or TXT file of prompts")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    args = ap.parse_args(argv)

    prompts = _read_prompts(args.prompts)
    loaded = load_model(args.model, adapter=args.peft_adapter)
    rows = generate_many(
        loaded,
        prompts,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    write_jsonl(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
