"""MMLU subset evaluation by log-prob scoring of A/B/C/D.

We pick a stratified subset (~200 questions across many subjects) to keep
runtime tractable on MPS while still giving a defensible signal. Scoring is
done by comparing the next-token log-probabilities for " A", " B", " C", " D"
after a standard MMLU prompt — a much more stable signal than open generation.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

LETTERS = ["A", "B", "C", "D"]
# Broad coverage: STEM + humanities + social-science + applied
TARGET_SUBJECTS = [
    "high_school_mathematics",
    "elementary_mathematics",
    "high_school_physics",
    "high_school_chemistry",
    "high_school_biology",
    "high_school_computer_science",
    "computer_security",
    "machine_learning",
    "college_mathematics",
    "abstract_algebra",
    "philosophy",
    "logical_fallacies",
    "professional_law",
    "management",
    "marketing",
    "global_facts",
    "miscellaneous",
    "high_school_world_history",
]


def build_subset(n_per_subject: int = 12, seed: int = 0) -> list[dict]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed)
    by_subject: dict[str, list[int]] = defaultdict(list)
    for i, ex in enumerate(ds):
        if ex["subject"] in TARGET_SUBJECTS:
            by_subject[ex["subject"]].append(i)
    out = []
    for subj, idxs in by_subject.items():
        rng.shuffle(idxs)
        for i in idxs[:n_per_subject]:
            ex = ds[i]
            out.append(
                {
                    "subject": ex["subject"],
                    "question": ex["question"],
                    "choices": list(ex["choices"]),
                    "answer": int(ex["answer"]),
                }
            )
    rng.shuffle(out)
    return out


def format_prompt(ex: dict) -> str:
    lines = [
        "The following is a multiple-choice question. Respond with only the letter of the correct answer.",
        "",
        f"Question: {ex['question']}",
    ]
    for letter, choice in zip(LETTERS, ex["choices"]):
        lines.append(f"{letter}. {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


@torch.no_grad()
def score(model, tok, ex: dict, device: str) -> tuple[int, list[float]]:
    prompt = format_prompt(ex)
    ids = tok(prompt, return_tensors="pt").to(device)
    out = model(**ids)
    last = out.logits[0, -1, :].float()
    log_probs = torch.log_softmax(last, dim=-1)
    # Score with " A", " B", ... and (fallback) "A", "B", ...
    scores = []
    for L in LETTERS:
        a = tok(" " + L, add_special_tokens=False).input_ids
        b = tok(L, add_special_tokens=False).input_ids
        cand = []
        if len(a) == 1:
            cand.append(log_probs[a[0]].item())
        if len(b) == 1:
            cand.append(log_probs[b[0]].item())
        if not cand:
            cand = [log_probs[a[0]].item()]
        scores.append(max(cand))
    pred = int(max(range(4), key=lambda i: scores[i]))
    return pred, scores


def evaluate(model, tok, examples, device, tag: str) -> dict:
    by_subj_correct: dict[str, int] = Counter()
    by_subj_total: dict[str, int] = Counter()
    rows = []
    t0 = time.time()
    for i, ex in enumerate(examples):
        pred, sc = score(model, tok, ex, device)
        ok = pred == ex["answer"]
        by_subj_correct[ex["subject"]] += int(ok)
        by_subj_total[ex["subject"]] += 1
        rows.append(
            {
                "subject": ex["subject"],
                "answer": ex["answer"],
                "pred": pred,
                "scores": sc,
                "correct": ok,
            }
        )
        if (i + 1) % 25 == 0:
            print(f"  [{tag}] {i+1}/{len(examples)} t={time.time()-t0:.0f}s")
    by_subj_acc = {
        s: by_subj_correct[s] / by_subj_total[s] for s in by_subj_total
    }
    overall = sum(by_subj_correct.values()) / sum(by_subj_total.values())
    return {
        "tag": tag,
        "n": len(examples),
        "overall_acc": overall,
        "by_subject_acc": by_subj_acc,
        "rows": rows,
        "wall_s": time.time() - t0,
    }


def load_base(model_id: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": device}
    )
    model.eval()
    return model, tok


def load_tuned(base_id: str, adapter_dir: str, device: str):
    tok = AutoTokenizer.from_pretrained(adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_id, dtype=torch.bfloat16, device_map={"": device}
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=str(ROOT / "checkpoints" / "qwen05b-reasoning-lora"))
    ap.add_argument("--n-per-subject", type=int, default=12)
    ap.add_argument("--out", default=str(RESULTS / "mmlu_results.json"))
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    examples = build_subset(args.n_per_subject)
    print(f"[mmlu] subset n={len(examples)} device={device}")

    print("[mmlu] === BASE ===")
    m, t = load_base(args.base, device)
    base_res = evaluate(m, t, examples, device, "base")
    del m
    torch.mps.empty_cache() if device == "mps" else None

    print("[mmlu] === TUNED ===")
    m, t = load_tuned(args.base, args.adapter, device)
    tuned_res = evaluate(m, t, examples, device, "tuned")
    del m
    torch.mps.empty_cache() if device == "mps" else None

    summary = {
        "base_overall": base_res["overall_acc"],
        "tuned_overall": tuned_res["overall_acc"],
        "delta": tuned_res["overall_acc"] - base_res["overall_acc"],
        "n": base_res["n"],
        "by_subject": {
            s: {
                "base": base_res["by_subject_acc"][s],
                "tuned": tuned_res["by_subject_acc"][s],
                "delta": tuned_res["by_subject_acc"][s] - base_res["by_subject_acc"][s],
            }
            for s in base_res["by_subject_acc"]
        },
        "base_wall_s": base_res["wall_s"],
        "tuned_wall_s": tuned_res["wall_s"],
    }
    Path(args.out).write_text(
        json.dumps(
            {"summary": summary, "base": base_res, "tuned": tuned_res}, indent=2
        )
    )
    print(f"[mmlu] base={summary['base_overall']:.3f} "
          f"tuned={summary['tuned_overall']:.3f} "
          f"delta={summary['delta']:+.3f} -> {args.out}")


if __name__ == "__main__":
    main()
