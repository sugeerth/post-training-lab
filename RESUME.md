# Resume Guide — Train Model Zoo

Everything in this directory is on local disk and survives laptop shutdown.
The Kaggle run is on Kaggle's servers and continues regardless of your laptop.

## What's already saved locally

```
/Users/fullfocus/train_model_zoo/
├── REPORT.md                              ← M3 Pro run final report (TL;DR + tables)
├── data/                                  ← 3055 train + 95 val SFT examples
│   ├── train.jsonl
│   └── val.jsonl
├── checkpoints/qwen05b-reasoning-lora/    ← LoRA adapter (35MB) + checkpoint-300
├── activations/                           ← per-neuron probes, base + tuned
├── results/                               ← MMLU (44.9 → 41.7), SWE proxy (50% → 100% diff-format)
├── logs/                                  ← train_log.jsonl, eval logs
├── src/                                   ← 7 Python scripts (data, train, evals, interp, report)
└── kaggle/                                ← notebook + metadata + last v4 logs
    ├── qwen-reasoning-train.ipynb
    ├── kernel-metadata.json
    └── build_notebook.py
```

## Kaggle run (continues on Kaggle's servers, lives independent of your laptop)

- **URL**: https://www.kaggle.com/code/sugmuru/qwen-reasoning-agentic-lora-t4x2
- **Slug**: `sugmuru/qwen-reasoning-agentic-lora-t4x2`
- **Latest version pushed**: v5 (status: RUNNING when you shut down)
- **Live progress**: open the URL above; cell outputs stream in the browser.

### Version history

| ver | result | reason |
|---|---|---|
| v1 | ERROR | pip-installed torch 2.10 incompatible with assigned P100 (sm_60 dropped) |
| v2 | ERROR | same — torch 2.10 stayed because Kaggle preinstalled it |
| v3 | ERROR | added accelerator metadata `nvidiaTeslaT4x2` (wrong string), Kaggle ignored it, P100 again |
| v4 | ERROR | force-downgrade torch to 2.5.1+cu121 → CUDA smoke test passed on P100, data+config succeeded, but `from_pretrained(dtype=)` broke on transformers 4.49 (needs `torch_dtype=`) |
| v5 | RUNNING | one-line fix: `dtype` → `torch_dtype`. Should run end-to-end. |

## When you come back, run these

```bash
# 1. Check final status
kaggle kernels status sugmuru/qwen-reasoning-agentic-lora-t4x2

# 2. Pull all output files (model, results, REPORT.md, logs)
kaggle kernels output sugmuru/qwen-reasoning-agentic-lora-t4x2 \
    -p ~/train_model_zoo/kaggle/output/

# 3. Read the Kaggle REPORT.md
cat ~/train_model_zoo/kaggle/output/REPORT.md
```

## If v4 errored too

Pull logs and inspect:
```bash
kaggle kernels output sugmuru/qwen-reasoning-agentic-lora-t4x2 -p /tmp/k_log/
python3 -c "
import json
log = json.load(open('/tmp/k_log/qwen-reasoning-agentic-lora-t4x2.log'))
for e in log[-50:]:
    s = e.get('data','').rstrip()
    if s and 'eta' not in s.lower(): print(f'[{e[\"time\"]:.0f}] {s}')
"
```

Most likely failure modes (in order of likelihood):

1. **Kaggle assigned an unavailable GPU again** → fix is in `build_notebook.py`:
   the pip install line force-installs `torch==2.5.1+cu121` which supports
   sm_60..sm_120 (P100, T4, A100, etc.). If it failed in install, downgrade
   to `torch==2.4.1+cu121` instead.

2. **Pip install transformers conflict** → narrow the version pin
   `"transformers>=4.46,<4.50"` in cell 2.

3. **OOM during training** → reduce `per_device_train_batch_size` from 2 → 1
   in the `%%writefile train.py` cell.

## How to push a new version

```bash
cd ~/train_model_zoo/kaggle
# Edit build_notebook.py if needed
python3 build_notebook.py     # regenerates qwen-reasoning-train.ipynb
kaggle kernels push           # push as new version, auto-runs
```

## What we already know works (M3 Pro local run)

| metric | base Qwen2.5-0.5B | tuned (LoRA, 300 steps) | Δ |
|---|---|---|---|
| MMLU subset (216 q, 18 subj) | 0.449 | 0.417 | -0.032 |
| MMLU abstract_algebra | 0.42 | 0.58 | +0.17 |
| MMLU hs_chemistry | 0.67 | 0.75 | +0.08 |
| MMLU machine_learning | 0.58 | 0.25 | -0.33 (forgetting) |
| SWE-bench Lite proxy: diff-format | 50% | 100% | +50pp |
| Train loss | 1.53 → 0.35 |  |  |
| Token accuracy | 75% → 92% |  |  |

Full report: `cat REPORT.md`
