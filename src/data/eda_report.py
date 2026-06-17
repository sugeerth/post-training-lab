from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List

from transformers import AutoTokenizer

from src.data.contamination import _load_eval_prompts, _load_train_mix, ngram_overlap
from src.data.length_bias import analyze_length_bias
from src.data.pref_mix import load_pref
from src.data.sft_mix import load_sft


SFT_MIXES = ["tulu3-50k", "smoltalk-magpie-ultra", "perfectblend-backup"]
PREF_MIXES = ["ultrafeedback", "helpsteer3-prefs", "magpie-pro-dpo", "capybara"]
EVAL_SETS = ["ifeval", "gsm8k"]
TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _sft_counts(tokenizer, name: str, sample: int) -> Dict[str, Any]:
    ds, err = _safe(load_sft, {"mix": name, "tokenizer": tokenizer, "seed": 42, "max_seq_length": 4096})
    if err:
        return {"mix": name, "error": err}
    n = len(ds)
    sub = ds.select(range(min(sample, n)))
    turns = []
    asst_lens = []
    for ex in sub:
        msgs = ex["messages"]
        turns.append(len(msgs))
        for m in msgs:
            if m["role"] == "assistant":
                asst_lens.append(len(tokenizer.encode(m["content"], add_special_tokens=False)))
    return {
        "mix": name,
        "n_rows": n,
        "sample": len(sub),
        "avg_turns": (sum(turns) / len(turns)) if turns else 0.0,
        "avg_assistant_tokens": (sum(asst_lens) / len(asst_lens)) if asst_lens else 0.0,
    }


def _pref_section(tokenizer, name: str, out_dir: str, sample: int) -> Dict[str, Any]:
    ds, err = _safe(load_pref, {"mix": name, "tokenizer": tokenizer, "seed": 42}, length_filter=False)
    if err:
        return {"mix": name, "error": err}
    n = len(ds)
    sub = ds.select(range(min(sample, n)))
    out_path = os.path.join(out_dir, f"length_bias_{name}")
    stats, lb_err = _safe(analyze_length_bias, sub, tokenizer, out_path)
    return {
        "mix": name,
        "n_rows": n,
        "sample": len(sub),
        "length_bias": stats,
        "length_bias_error": lb_err,
        "plot": out_path + ".png",
        "json": out_path + ".json",
    }


def _contam_section(train_mix: str, eval_name: str, n_sample: int, max_train: int) -> Dict[str, Any]:
    try:
        eval_prompts = _load_eval_prompts(eval_name, n_sample)
        train_texts = _load_train_mix(train_mix, max_train)
    except Exception as e:
        return {"train_mix": train_mix, "eval": eval_name, "error": f"{type(e).__name__}: {e}"}
    rows = ngram_overlap(train_texts, eval_prompts, n=8, threshold=0.4)
    return {
        "train_mix": train_mix,
        "eval": eval_name,
        "n_eval_sampled": len(eval_prompts),
        "n_train_texts": len(train_texts),
        "n_contaminated": len(rows),
        "examples": rows[:5],
    }


def _md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Post-Training Data EDA")
    lines.append("")
    lines.append(f"Tokenizer: `{TOKENIZER_NAME}`")
    lines.append("")
    lines.append("## SFT mixes")
    lines.append("")
    lines.append("| mix | rows | avg turns | avg asst tokens | error |")
    lines.append("|---|---:|---:|---:|---|")
    for s in report["sft"]:
        if "error" in s:
            lines.append(f"| {s['mix']} | - | - | - | {s['error']} |")
        else:
            lines.append(
                f"| {s['mix']} | {s['n_rows']} | {s['avg_turns']:.2f} | {s['avg_assistant_tokens']:.1f} | |"
            )
    lines.append("")
    lines.append("## Preference mixes — length bias (DPO failure mode #1)")
    lines.append("")
    lines.append("| mix | rows | mean Δ | median Δ | p10 | p90 | frac chosen longer | plot |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for s in report["pref"]:
        if "error" in s:
            lines.append(f"| {s['mix']} | - | - | - | - | - | - | {s['error']} |")
            continue
        lb = s.get("length_bias") or {}
        if not lb:
            lines.append(f"| {s['mix']} | {s.get('n_rows','?')} | - | - | - | - | - | {s.get('length_bias_error','')} |")
            continue
        lines.append(
            f"| {s['mix']} | {s['n_rows']} | {lb['mean']:.1f} | {lb['median']:.1f} | "
            f"{lb['p10']:.1f} | {lb['p90']:.1f} | {lb['frac_chosen_longer']:.2%} | `{s['plot']}` |"
        )
    lines.append("")
    lines.append("Interpretation: large positive mean Δ means chosen is systematically longer than rejected — DPO will exploit this. Aim for |mean Δ| small and frac_chosen_longer near 0.5 after filtering.")
    lines.append("")
    lines.append("## Contamination (eval prompts ∩ train n-grams, n=8, threshold=0.4)")
    lines.append("")
    lines.append("| train | eval | sampled eval | train texts | contaminated |")
    lines.append("|---|---|---:|---:|---:|")
    for s in report["contamination"]:
        if "error" in s:
            lines.append(f"| {s['train_mix']} | {s['eval']} | - | - | {s['error']} |")
        else:
            lines.append(
                f"| {s['train_mix']} | {s['eval']} | {s['n_eval_sampled']} | {s['n_train_texts']} | {s['n_contaminated']} |"
            )
    lines.append("")
    lines.append("Note: eval prompts are sampled (≈20 by default) against the full configured train slice. For a definitive check, raise --n-sample.")
    lines.append("")
    return "\n".join(lines)


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="artifacts/eda")
    p.add_argument("--pref-sample", type=int, default=2000)
    p.add_argument("--sft-sample", type=int, default=1000)
    p.add_argument("--contam-eval-sample", type=int, default=20)
    p.add_argument("--contam-max-train", type=int, default=20000)
    p.add_argument("--tokenizer", default=TOKENIZER_NAME)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    report: Dict[str, Any] = {"sft": [], "pref": [], "contamination": []}

    for name in SFT_MIXES:
        report["sft"].append(_sft_counts(tok, name, args.sft_sample))

    for name in PREF_MIXES:
        report["pref"].append(_pref_section(tok, name, args.out_dir, args.pref_sample))

    random.seed(42)
    for train_mix in SFT_MIXES:
        for ev in EVAL_SETS:
            report["contamination"].append(
                _contam_section(train_mix, ev, args.contam_eval_sample, args.contam_max_train)
            )

    md = _md(report)
    md_path = os.path.join(args.out_dir, "EDA.md")
    with open(md_path, "w") as f:
        f.write(md)
    with open(os.path.join(args.out_dir, "EDA.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {md_path}")


if __name__ == "__main__":
    _cli()
