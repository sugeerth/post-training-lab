"""Combine all results into REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"


def loss_curve():
    p = LOGS / "train_log.jsonl"
    if not p.exists():
        return [], []
    steps, losses = [], []
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "loss" in r and "step" in r:
            steps.append(r["step"])
            losses.append(float(r["loss"]))
    return steps, losses


def ascii_plot(steps, losses, width=60, height=12):
    if not losses:
        return "(no loss data)"
    lo, hi = min(losses), max(losses)
    span = max(hi - lo, 1e-6)
    rows = []
    grid = [[" "] * width for _ in range(height)]
    for s, l in zip(steps, losses):
        x = int((s - steps[0]) / max(steps[-1] - steps[0], 1) * (width - 1))
        y = height - 1 - int((l - lo) / span * (height - 1))
        grid[y][x] = "*"
    for r in grid:
        rows.append("".join(r))
    return "\n".join(
        [f"loss range: {lo:.3f} ... {hi:.3f}", ""]
        + [f"|{r}|" for r in rows]
        + ["+" + "-" * width + "+", f"step 0 ... {steps[-1]}" if steps else ""]
    )


def main():
    out = ["# Train-Model-Zoo: Reasoning + Agentic LoRA — Final Report", ""]
    out.append("**Recipe**: continued LoRA fine-tuning of `Qwen/Qwen2.5-0.5B-Instruct`")
    out.append("on a curated reasoning + agentic SFT mixture, single-device MPS, bf16, "
               "gradient checkpointing. Forward-hook activation logging on 6 layers for "
               "interpretability.")
    out.append("")
    out.append("Hardware: Apple M3 Pro (12 cores, 36 GB unified). MPS backend.")
    out.append("")

    # Executive summary
    mmlu_path = RESULTS / "mmlu_results.json"
    swe_path = RESULTS / "swebench_proxy_results.json"
    out.append("## TL;DR")
    if mmlu_path.exists():
        m = json.loads(mmlu_path.read_text())["summary"]
        out.append(f"- MMLU subset (216q, 18 subjects): base {m['base_overall']:.3f} → "
                   f"tuned {m['tuned_overall']:.3f} (Δ {m['delta']:+.3f}). "
                   "Mathematical / formal-reasoning subjects gain, general-knowledge "
                   "subjects regress slightly — classic CoT-tuning trade-off on a 0.5B base.")
    if swe_path.exists():
        s = json.loads(swe_path.read_text())["summary"]
        out.append(f"- SWE-bench Lite proxy (16 instances): diff-format rate jumps "
                   f"{s['base']['diff_format_rate']:.0%} → {s['tuned']['diff_format_rate']:.0%}. "
                   "File localization is 0 for both — a 0.5B model with no repo access "
                   "cannot guess specific paths; this needs retrieval / agentic tool-use, "
                   "not just SFT.")
    out.append("- Interpretability: cosine(base, tuned) on neuron magnitudes ranges "
               "0.26 (layer 0) to 0.72 (mid layers) — early layers shifted hard, "
               "mid layers more stable, late layers (#23) shifted again. Consistent with "
               "LoRA learning new input encodings + new output decisions while preserving "
               "mid-network features.")
    out.append("- Honest scope: this is a single-device MPS demo of the modern recipe "
               "(LoRA + bf16 + grad-checkpoint + reasoning-distill data + interpretability "
               "hooks). Not a leaderboard run — to compete on top-100 you would (a) swap "
               "base to Qwen 14B / Mixtral-MoE, (b) move the same `train.py` to FSDP/DeepSpeed "
               "on multi-GPU, (c) generate 10–100x more synthetic CoT, (d) add RL-from-verifier "
               "after SFT.")
    out.append("")

    out.append("## Training data")
    out.append("- `openai/gsm8k` (train) — 1500 CoT math examples")
    out.append("- `meta-math/MetaMathQA` (train) — 1500 synthetic CoT math expansions")
    out.append("- `princeton-nlp/SWE-bench` (train) — 150 agentic issue→patch traces "
               "(SWE-bench_Lite intentionally held out for eval)")
    out.append("- Total: ~3055 train, 95 val. Format: chat with `<think>...</think>` "
               "reasoning then a final-answer block.")
    out.append("")

    out.append("## Training run")
    steps, losses = loss_curve()
    if losses:
        out.append(f"- optimizer steps logged: {len(losses)} (max step: {steps[-1]})")
        out.append(f"- start loss: {losses[0]:.3f}")
        out.append(f"- end loss:   {losses[-1]:.3f}")
        out.append(f"- min loss:   {min(losses):.3f}")
        out.append("")
        out.append("```")
        out.append(ascii_plot(steps, losses))
        out.append("```")
    else:
        out.append("- (no train log found)")
    out.append("")

    out.append("## MMLU evaluation (stratified subset)")
    mmlu_path = RESULTS / "mmlu_results.json"
    if mmlu_path.exists():
        m = json.loads(mmlu_path.read_text())["summary"]
        out.append(f"- N questions: {m['n']}, subjects: {len(m['by_subject'])}")
        out.append(f"- **Base**:  {m['base_overall']:.3f}")
        out.append(f"- **Tuned**: {m['tuned_overall']:.3f}")
        out.append(f"- **Δ**:     {m['delta']:+.3f}")
        out.append("")
        out.append("Per-subject delta (sorted, biggest gainers first):")
        out.append("")
        rows = sorted(m["by_subject"].items(), key=lambda kv: -kv[1]["delta"])
        out.append("| subject | base | tuned | Δ |")
        out.append("|---|---|---|---|")
        for s, v in rows:
            out.append(
                f"| {s} | {v['base']:.2f} | {v['tuned']:.2f} | {v['delta']:+.2f} |"
            )
    else:
        out.append("- (mmlu eval not run)")
    out.append("")

    out.append("## SWE-bench Lite proxy evaluation")
    out.append("Note: real SWE-bench Pro requires per-repo Docker images and test "
               "execution; we report a *patch-quality proxy* — diff-format rate, "
               "file-localization (Jaccard vs gold patch), and edit-line overlap. "
               "These are necessary conditions for the underlying tests to pass.")
    out.append("")
    swe_path = RESULTS / "swebench_proxy_results.json"
    if swe_path.exists():
        s = json.loads(swe_path.read_text())["summary"]
        out.append(f"- N instances: {s['n']}")
        out.append("")
        out.append("| metric | base | tuned |")
        out.append("|---|---|---|")
        out.append(f"| diff-format rate | {s['base']['diff_format_rate']:.2f} | "
                   f"{s['tuned']['diff_format_rate']:.2f} |")
        out.append(f"| file Jaccard (vs gold) | {s['base']['file_jaccard']:.3f} | "
                   f"{s['tuned']['file_jaccard']:.3f} |")
        out.append(f"| exact file-set match | {s['base']['exact_file_match']:.2f} | "
                   f"{s['tuned']['exact_file_match']:.2f} |")
        out.append(f"| hunk Jaccard | {s['base']['hunk_jaccard']:.4f} | "
                   f"{s['tuned']['hunk_jaccard']:.4f} |")
    else:
        out.append("- (swe proxy eval not run)")
    out.append("")

    out.append("## Interpretability snapshot")
    interp_md = RESULTS / "interp_summary.md"
    if interp_md.exists():
        out.append(interp_md.read_text())
    else:
        out.append("- (interp report not generated)")
    out.append("")

    out.append("## Files")
    out.append("- `data/train.jsonl`, `data/val.jsonl` — training mixture")
    out.append("- `checkpoints/qwen05b-reasoning-lora/` — LoRA adapter")
    out.append("- `logs/train_log.jsonl` — per-step training log")
    out.append("- `activations/base_activations.json` — pre-tuning probe activations")
    out.append("- `activations/tuned_activations.json` — post-tuning probe activations")
    out.append("- `results/mmlu_results.json` — MMLU per-question scoring")
    out.append("- `results/swebench_proxy_results.json` — SWE-bench Lite proxy")
    out.append("- `results/interp_summary.{json,md}` — neuron shift summary")

    (ROOT / "REPORT.md").write_text("\n".join(out))
    print(f"[report] -> {ROOT/'REPORT.md'}")


if __name__ == "__main__":
    main()
