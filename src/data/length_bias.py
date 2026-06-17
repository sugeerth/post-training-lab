from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

import numpy as np


def _tok_len(tokenizer, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer.encode(text, add_special_tokens=False))


def analyze_length_bias(dataset, tokenizer, out_path: str) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    deltas = []
    chosen_lens = []
    rejected_lens = []
    for ex in dataset:
        lc = _tok_len(tokenizer, ex["chosen"])
        lr = _tok_len(tokenizer, ex["rejected"])
        chosen_lens.append(lc)
        rejected_lens.append(lr)
        deltas.append(lc - lr)

    arr = np.array(deltas, dtype=np.float64)
    stats = {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "median": float(np.median(arr)) if arr.size else 0.0,
        "p10": float(np.percentile(arr, 10)) if arr.size else 0.0,
        "p50": float(np.percentile(arr, 50)) if arr.size else 0.0,
        "p90": float(np.percentile(arr, 90)) if arr.size else 0.0,
        "frac_chosen_longer": float((arr > 0).mean()) if arr.size else 0.0,
        "mean_chosen_len": float(np.mean(chosen_lens)) if chosen_lens else 0.0,
        "mean_rejected_len": float(np.mean(rejected_lens)) if rejected_lens else 0.0,
    }

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(arr, bins=60, color="#3a7", edgecolor="black", linewidth=0.3)
        ax.axvline(0, color="k", linestyle="--", linewidth=0.8)
        ax.axvline(stats["mean"], color="r", linestyle="-", linewidth=0.8, label=f"mean={stats['mean']:.1f}")
        ax.set_xlabel("len(chosen) - len(rejected) [tokens]")
        ax.set_ylabel("count")
        ax.set_title("Preference Length Bias")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path + ".png", dpi=120)
        plt.close(fig)
    except Exception as e:
        stats["_plot_error"] = str(e)

    with open(out_path + ".json", "w") as f:
        json.dump(stats, f, indent=2)

    return stats


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="named pref mix (e.g. ultrafeedback)")
    p.add_argument("--out", required=True, help="output path prefix (no extension)")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max-rows", type=int, default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer

    from src.data.pref_mix import load_pref

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ds = load_pref({"mix": args.dataset, "tokenizer": tok, "seed": 42}, length_filter=False)
    if args.max_rows:
        ds = ds.select(range(min(args.max_rows, len(ds))))
    stats = analyze_length_bias(ds, tok, args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _cli()
