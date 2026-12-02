# qwen-lora-reasoning (Train-Model-Zoo)

Continued **LoRA fine-tuning of `Qwen/Qwen2.5-0.5B-Instruct`** on a curated reasoning +
agentic SFT mixture — single-device **Apple Silicon (MPS)**, bf16, gradient checkpointing,
with forward-hook activation logging for interpretability. A faithful demo of the modern
small-model post-training recipe, with honest evals (not a leaderboard run).

## Results (M3 Pro, 36 GB)
| Eval | Base | Tuned | Δ |
|---|---|---|---|
| MMLU subset (216q, 18 subjects) | 0.449 | 0.417 | −0.032 — math/formal-reasoning gains, general-knowledge regresses (classic CoT trade-off on a 0.5B base) |
| SWE-bench Lite proxy (16) — diff-format rate | 50% | **100%** | learns to emit valid patches; file-localization stays 0 (needs retrieval/tool-use, not just SFT) |
| Interpretability | — | — | cosine(base,tuned) neuron magnitude 0.26 (layer 0) → 0.72 (mid) — early layers shift hard, mid stable |

## Training data (~3055 train / 95 val)
`gsm8k` (1500 CoT) · `MetaMathQA` (1500 synthetic CoT) · `SWE-bench` (150 issue→patch traces;
SWE-bench Lite held out). Chat format with `<think>…</think>` reasoning + final-answer block.

## Layout
```
src/            7 scripts: data, train, evals, interpretability, report
data/           train.jsonl / val.jsonl  (gitignored)
checkpoints/    LoRA adapter + checkpoint-300  (gitignored)
activations/    per-neuron probes, base + tuned
results/        MMLU + SWE-proxy outputs
kaggle/         Kaggle notebook + metadata
REPORT.md       full report (tables + honest-scope section)
RESUME.md       guide to what's saved where
```

See **`REPORT.md`** for the full write-up. To scale: swap the base to 14B/MoE, move `train.py`
to FSDP/DeepSpeed, generate 10–100× more synthetic CoT, and add RL-from-verifier after SFT.

> Status: private snapshot. Checkpoints/datasets are gitignored — only source + reports are tracked.
