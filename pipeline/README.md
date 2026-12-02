# post-training-pipeline

An agentic post-training pipeline on a budget, built around the
`Qwen/Qwen2.5-1.5B-Instruct` base. It runs EDA, SFT, a preference-optimization
phase (DPO / ORPO / SimPO), optionally GRPO, then a unified eval + report.

## Pipeline

```
        +-------+     +-----+     +-----------------+     +----------------+     +--------+
input → |  EDA  | --> | SFT | --> | DPO | ORPO | SP | --> | GRPO (optional)| --> | REPORT |
        +-------+     +-----+     +-----------------+     +----------------+     +--------+
```

Each arrow is a phase in `scripts/orchestrate.py`. Phase 4 is the eval + report.

## Hardware tiers

| Tier      | Hardware                    | Use for                                   |
|-----------|-----------------------------|-------------------------------------------|
| Kaggle    | 2x T4 (16 GB) free          | Phase 0 smoke, small SFT, eval            |
| Colab     | 1x T4 / L4 (free/Pro)       | SFT + DPO iterations                      |
| Vast.ai   | 1x A6000 / A100 rental      | Full pipeline incl. GRPO + agentic loop   |

Real training requires CUDA. The macOS dev box is for scaffolding only.

## How to run

1. `make install`
2. `make preflight` — verifies Python, CUDA (if present), and HF cache.
3. `make eda` — produces `results/eda_report.md` + plots.
4. Upload `notebooks/kaggle_phase0_smoke.ipynb` to Kaggle, run it end-to-end,
   and download the loss curve into `results/`.
5. `make phase1` — SFT (run on a GPU host or via the `kaggle_sft` notebook).
6. `make phase2` — preference optimization (DPO / ORPO / SimPO).
7. `make phase3` — GRPO (optional, gated by budget).
8. `make phase4` → writes `results/REPORT.md`.

For one-shot execution: `make all`. For a plan-only walkthrough: `make dry-run`.

## File map

| Path                    | Purpose                                                |
|-------------------------|--------------------------------------------------------|
| `Makefile`              | Top-level entry points for every phase.                |
| `requirements.txt`      | Pinned ML deps + utilities.                            |
| `pyproject.toml`        | Editable install metadata.                             |
| `configs/`              | YAML configs (sft, dpo, orpo, simpo, grpo, rft, eval). |
| `infra/preflight.py`    | Hardware / env sanity checks.                          |
| `scripts/orchestrate.py`| Phase orchestrator (entry point for `make phase*`).    |
| `scripts/eval_baseline.py` | Runs full eval on the unmodified base model.        |
| `src/data/`             | Dataset loaders + EDA report.                          |
| `src/sft/`              | Phase 1 — supervised fine-tuning.                      |
| `src/prefopt/`          | Phase 2 — DPO / ORPO / SimPO.                          |
| `src/grpo/`             | Phase 3 — GRPO.                                        |
| `src/eval/`             | Eval battery + judges.                                 |
| `src/agentic/`          | Agentic experiment runner.                             |
| `src/results.py`        | Aggregates results into `results/REPORT.md`.           |
| `notebooks/`            | Kaggle / Colab notebooks (smoke, SFT).                 |
| `artifacts/`            | Training outputs, caches, logs (gitignored).           |
| `results/`              | Eval JSONs + REPORT.md + plots.                        |
| `tests/`                | Unit tests.                                            |

## Known failure modes

Each row maps a known risk to the file/function that mitigates it.

| Failure mode                          | Mitigation                                                |
|---------------------------------------|-----------------------------------------------------------|
| CUDA OOM during SFT                   | `src/sft/train.py::auto_batch_size`                       |
| Tokenizer pad/EOS mismatch on Qwen    | `src/data/tokenizer.py::configure_pad_token`              |
| DPO reference-model drift             | `src/prefopt/dpo.py::freeze_reference_model`              |
| Judge API rate limits / cost blow-up  | `src/eval/judge.py::CachedJudge` (uses `artifacts/judge_cache/`) |
| GRPO reward hacking                   | `src/grpo/rewards.py::composite_reward` + length penalty  |
| Eval harness version skew             | `configs/eval.yaml` pins benchmark list + sample limits   |
| Kaggle fork-based CUDA crash          | `notebooks/kaggle_*.ipynb` uses `accelerate launch`       |
| HF Hub push silently failing          | `infra/preflight.py::check_hf_token`                      |
| Resume from interrupted training      | `src/sft/train.py::resume_from_checkpoint`                |
| Mac dev box vs. CUDA training mismatch | `infra/preflight.py` warns when CUDA missing             |

Note: **Real training requires CUDA. macOS dev box is for scaffolding only.**
