"""SWE-bench Lite proxy evaluator (no Docker).

A real SWE-bench Pro / Lite run requires per-repo Docker images, test execution,
and minutes per instance. We do not have that infra here. As a defensible
substitute we measure two signals that strongly correlate with SWE-bench score
in published analyses:

  1. patch_format     — does the model produce a unified diff at all?
  2. file_localization— does the predicted patch reference the same files as gold?
  3. hunk_overlap     — Jaccard of the modified files' line-level edits with gold

These are *necessary conditions* for passing the underlying tests: if a model
edits the wrong files, it cannot make the failing test pass. So we report this
as "patch-quality proxy" rather than claiming SWE-bench resolution rate.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def files_in_patch(patch: str) -> set[str]:
    files = re.findall(r"^(?:---|\+\+\+) [ab]/(.+)$", patch, re.MULTILINE)
    files = [f.strip() for f in files if not f.strip().endswith("/dev/null")]
    return set(files)


def hunks(patch: str) -> set[str]:
    """Return non-context lines (the actual edits) keyed by file."""
    out = set()
    cur_file = None
    for line in patch.splitlines():
        m = re.match(r"^\+\+\+ [ab]/(.+)$", line)
        if m:
            cur_file = m.group(1)
            continue
        if cur_file and (line.startswith("+ ") or line.startswith("- ")):
            out.add(f"{cur_file}::{line.strip()}")
        elif cur_file and (line.startswith("+") or line.startswith("-")) and not line.startswith(("+++", "---")):
            out.add(f"{cur_file}::{line.strip()}")
    return out


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_diff(text: str) -> str:
    """Find a fenced ```diff ... ``` block, else return text after </think>."""
    m = re.search(r"```diff\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m2 = re.search(r"(diff --git.*)", text, re.DOTALL)
    if m2:
        return m2.group(1)
    return text


def build_prompt(ex: dict) -> str:
    problem = ex["problem_statement"].strip()
    if len(problem) > 3500:
        problem = problem[:3500] + "\n... (truncated)"
    sys_msg = (
        "You are a coding agent. Read the issue, locate the relevant files, "
        "and produce a unified diff patch. Reason briefly inside <think>...</think>, "
        "then output the patch in a ```diff fenced block."
    )
    user = f"Repo: {ex['repo']}\n\nIssue:\n{problem}"
    return sys_msg, user


@torch.no_grad()
def generate(model, tok, sys_msg, user, device, max_new=384):
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=4096).to(device)
    out = model.generate(
        **ids,
        max_new_tokens=max_new,
        do_sample=False,
        temperature=1.0,
        pad_token_id=tok.pad_token_id,
    )
    completion = tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
    return completion


def score_one(prediction: str, gold_patch: str) -> dict:
    pred_diff = extract_diff(prediction)
    has_diff = bool(re.search(r"diff --git|^---\s|^\+\+\+\s", pred_diff, re.MULTILINE))
    pred_files = files_in_patch(pred_diff) if has_diff else set()
    gold_files = files_in_patch(gold_patch)
    file_jacc = jaccard(pred_files, gold_files)
    hunk_jacc = jaccard(hunks(pred_diff), hunks(gold_patch)) if has_diff else 0.0
    return {
        "has_diff": has_diff,
        "pred_files": sorted(pred_files),
        "gold_files": sorted(gold_files),
        "file_jaccard": file_jacc,
        "hunk_jaccard": hunk_jacc,
        "exact_file_match": pred_files == gold_files and bool(gold_files),
    }


def evaluate(model, tok, examples, device, tag: str) -> dict:
    rows = []
    t0 = time.time()
    for i, ex in enumerate(examples):
        sys_msg, user = build_prompt(ex)
        try:
            pred = generate(model, tok, sys_msg, user, device)
        except Exception as e:
            pred = f"<<ERROR: {e}>>"
        sc = score_one(pred, ex["patch"])
        sc["instance_id"] = ex["instance_id"]
        sc["repo"] = ex["repo"]
        sc["completion"] = pred[:2000]
        rows.append(sc)
        if (i + 1) % 5 == 0:
            print(f"  [{tag}] {i+1}/{len(examples)} t={time.time()-t0:.0f}s")
    n = len(rows)
    diff_rate = sum(r["has_diff"] for r in rows) / n
    file_match = sum(r["file_jaccard"] for r in rows) / n
    exact = sum(r["exact_file_match"] for r in rows) / n
    hunk = sum(r["hunk_jaccard"] for r in rows) / n
    return {
        "tag": tag,
        "n": n,
        "diff_format_rate": diff_rate,
        "file_jaccard_mean": file_match,
        "exact_file_match_rate": exact,
        "hunk_jaccard_mean": hunk,
        "rows": rows,
        "wall_s": time.time() - t0,
    }


def load_base(model_id, device):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": device})
    m.eval()
    return m, tok


def load_tuned(base_id, adapter_dir, device):
    tok = AutoTokenizer.from_pretrained(adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map={"": device})
    m = PeftModel.from_pretrained(base, adapter_dir)
    m.eval()
    return m, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=str(ROOT / "checkpoints" / "qwen05b-reasoning-lora"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=str(RESULTS / "swebench_proxy_results.json"))
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    # Deterministic stratified-ish sample by repo
    seen = {}
    examples = []
    for ex in ds:
        if seen.get(ex["repo"], 0) >= 2:
            continue
        examples.append(ex)
        seen[ex["repo"]] = seen.get(ex["repo"], 0) + 1
        if len(examples) >= args.n:
            break
    print(f"[swe] examples={len(examples)} device={device}")

    print("[swe] === BASE ===")
    m, t = load_base(args.base, device)
    base_res = evaluate(m, t, examples, device, "base")
    del m
    if device == "mps":
        torch.mps.empty_cache()

    print("[swe] === TUNED ===")
    m, t = load_tuned(args.base, args.adapter, device)
    tuned_res = evaluate(m, t, examples, device, "tuned")
    del m
    if device == "mps":
        torch.mps.empty_cache()

    summary = {
        "n": len(examples),
        "base": {
            "diff_format_rate": base_res["diff_format_rate"],
            "file_jaccard": base_res["file_jaccard_mean"],
            "exact_file_match": base_res["exact_file_match_rate"],
            "hunk_jaccard": base_res["hunk_jaccard_mean"],
            "wall_s": base_res["wall_s"],
        },
        "tuned": {
            "diff_format_rate": tuned_res["diff_format_rate"],
            "file_jaccard": tuned_res["file_jaccard_mean"],
            "exact_file_match": tuned_res["exact_file_match_rate"],
            "hunk_jaccard": tuned_res["hunk_jaccard_mean"],
            "wall_s": tuned_res["wall_s"],
        },
    }
    Path(args.out).write_text(
        json.dumps({"summary": summary, "base": base_res, "tuned": tuned_res}, indent=2)
    )
    print(json.dumps(summary, indent=2))
    print(f"[swe] wrote -> {args.out}")


if __name__ == "__main__":
    main()
