# post-training-lab

**Post-training small open models with SFT, DPO and GRPO, from the loss function up to a full
pipeline.** Five projects that used to live in six repos, ordered from "read it in one sitting" to
"run the whole thing".

| Folder | What it is | Model | Start here if you want to |
|---|---|---|---|
| [`dpo-from-scratch/`](dpo-from-scratch/) | DPO written by hand and checked against TRL's implementation | Qwen2.5-0.5B | understand the DPO loss |
| [`finetuning-walkthrough/`](finetuning-walkthrough/) | SFT, reward model, DPO, then GRPO, end to end on a laptop | 135M-parameter model | see the whole sequence in minutes |
| [`focus-dpo/`](focus-dpo/) | DPO + LoRA on a small curated preference set, in two task variants | Qwen2.5-1.5B | tune behaviour with few examples |
| [`lora-reasoning/`](lora-reasoning/) | LoRA SFT for reasoning, with activation logging before and after | Qwen 0.5B | look at what tuning changed inside |
| [`pipeline/`](pipeline/) | Orchestrated data checks, SFT, DPO / ORPO / SimPO, optional GRPO, evaluation | Qwen | run a multi-stage pipeline |

Each folder is self-contained: its own README, dependencies and results. Nothing is imported
across folders.

## Try it in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sugeerth/post-training-lab/blob/main/dpo-from-scratch/run_colab.ipynb)

[`dpo-from-scratch/run_colab.ipynb`](dpo-from-scratch/run_colab.ipynb) fine-tunes Qwen2.5-0.5B with DPO and LoRA on a free Colab T4 GPU in about 35 minutes. It is self-contained and installs its own dependencies.

## The two `focus-dpo` variants

`focus-dpo/emotional-support` and `focus-dpo/single-activity` share the same training and
evaluation code. They differ in the system prompt (`src/data_utils.py`), the preference data
under `data/`, and the committed results. They are kept side by side, each with its own history,
so the results in each folder stay tied to the exact code that produced them.

## Tests

```bash
# pipeline: runs without the GPU stack
cd pipeline && pip install pyyaml numpy requests pytest && pytest -q tests/

# dpo-from-scratch: needs torch and trl
cd dpo-from-scratch && pip install -r requirements.txt && pytest -q test_dpo_loss.py
```

CI (`.github/workflows/ci.yml`) runs the `pipeline` tests and the lint and smoke checks for both
`focus-dpo` variants. The training scripts themselves need a GPU or Apple Silicon and are not
run in CI.

## Where this came from

Commit history from each original repo is preserved under its folder.

| Folder | Original repo |
|---|---|
| `dpo-from-scratch/` | `sugeerth/dpo_explain` |
| `finetuning-walkthrough/` | `sugeerth/llm-finetuning-lab` |
| `focus-dpo/emotional-support/` | `sugeerth/focus-dpo` |
| `focus-dpo/single-activity/` | `sugeerth/focus-dpo-lora` |
| `lora-reasoning/` | `sugeerth/qwen-lora-reasoning` |
| `pipeline/` | `sugeerth/qwen-posttraining-pipeline` |

Links inside `dpo-from-scratch/` and `finetuning-walkthrough/` (Colab buttons, live pages) still
point at the original public repos.

## License

MIT. See [LICENSE](LICENSE).
