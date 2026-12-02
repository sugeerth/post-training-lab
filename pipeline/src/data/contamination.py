from __future__ import annotations

import argparse
import json
import os
import random
import re
from typing import Any, Dict, Iterable, List, Set


_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def _ngrams(tokens: List[str], n: int) -> Set[tuple]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_overlap(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    n: int = 8,
    threshold: float = 0.4,
) -> List[Dict[str, Any]]:
    train_ngrams: Set[tuple] = set()
    for t in train_texts:
        train_ngrams.update(_ngrams(_tokenize(t), n))

    results = []
    for idx, e in enumerate(eval_texts):
        e_ng = _ngrams(_tokenize(e), n)
        if not e_ng:
            continue
        hits = len(e_ng & train_ngrams)
        frac = hits / len(e_ng)
        if frac >= threshold:
            results.append(
                {
                    "eval_idx": idx,
                    "frac_overlap": frac,
                    "n_eval_ngrams": len(e_ng),
                    "n_hits": hits,
                    "eval_text": e[:300],
                }
            )
    return results


def _load_train_mix(name: str, max_train: int) -> List[str]:
    from datasets import load_dataset

    if name == "tulu3-50k":
        ds = load_dataset("allenai/tulu-3-sft-mixture", split="train")
        ds = ds.shuffle(seed=42).select(range(min(50000, len(ds))))
        texts = []
        for ex in ds:
            for m in ex.get("messages", []):
                c = m.get("content")
                if c:
                    texts.append(str(c))
            if len(texts) >= max_train:
                break
        return texts[:max_train]
    if name == "smoltalk-magpie-ultra":
        ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train")
        texts = []
        for ex in ds:
            for m in ex.get("messages", []):
                c = m.get("content")
                if c:
                    texts.append(str(c))
            if len(texts) >= max_train:
                break
        return texts[:max_train]
    if name == "perfectblend-backup":
        ds = load_dataset("mlabonne/open-perfectblend", split="train")
        texts = []
        for ex in ds:
            for m in (ex.get("conversations") or []):
                v = m.get("value") or m.get("content")
                if v:
                    texts.append(str(v))
            if len(texts) >= max_train:
                break
        return texts[:max_train]
    raise ValueError(f"unknown train mix: {name}")


def _load_eval_prompts(name: str, n_sample: int) -> List[str]:
    from datasets import load_dataset

    if name == "ifeval":
        ds = load_dataset("google/IFEval", split="train")
        prompts = [str(x.get("prompt", "")) for x in ds]
    elif name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        prompts = [str(x.get("question", "")) for x in ds]
    elif name == "mmlu":
        ds = load_dataset("cais/mmlu", "all", split="test")
        prompts = [str(x.get("question", "")) for x in ds]
    else:
        raise ValueError(f"unknown eval: {name}")

    random.seed(42)
    if len(prompts) > n_sample:
        prompts = random.sample(prompts, n_sample)
    return prompts


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--train-mix", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--n-sample", type=int, default=20)
    p.add_argument("--max-train", type=int, default=50000)
    args = p.parse_args()

    eval_prompts = _load_eval_prompts(args.eval, args.n_sample)
    train_texts = _load_train_mix(args.train_mix, args.max_train)

    rows = ngram_overlap(train_texts, eval_prompts, n=args.n, threshold=args.threshold)

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "train_mix": args.train_mix,
        "eval": args.eval,
        "n": args.n,
        "threshold": args.threshold,
        "n_eval_sampled": len(eval_prompts),
        "n_train_texts": len(train_texts),
        "note": "Eval prompts are sampled; train side uses up to --max-train texts.",
        "contaminated": rows,
        "n_contaminated": len(rows),
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps({k: v for k, v in payload.items() if k != "contaminated"}, indent=2))


if __name__ == "__main__":
    _cli()
