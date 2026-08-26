# llm-finetuning-lab

A complete, laptop-scale walkthrough of how modern LLMs are fine-tuned — **SFT →
reward model → DPO (RLHF) → GRPO (RFT)** — implemented on a real 135M-parameter
model with [TRL](https://huggingface.co/docs/trl), runnable end-to-end in a few
minutes on a MacBook (or any CUDA GPU / CPU).

**▶ Interactive explainer: [sugeerth.github.io/llm-finetuning-lab](https://sugeerth.github.io/llm-finetuning-lab/)** —
a visual companion where you can drag SFT training progress, train a reward model
with your own preference clicks, discover reward hacking with a β slider, and run
GRPO group updates by hand.

## The pipeline

| Stage | Script | Technique | Signal |
|---|---|---|---|
| 1 | `src/01_sft.py` | Supervised fine-tuning (`SFTTrainer`) | Demonstrations |
| 2 | `src/02_reward_model.py` | Bradley–Terry reward model (`RewardTrainer`) | Human preference pairs |
| 3 | `src/03_dpo.py` | Direct Preference Optimization (`DPOTrainer`) | Same pairs, optimized directly |
| 4 | `src/04_grpo_rft.py` | Reinforcement fine-tuning with GRPO (`GRPOTrainer`) | A programmatic verifier |

Each stage builds on the last: SFT teaches the base model a User/Assistant
format from ~75 demonstration pairs; the reward model learns to score answers
from 60 chosen/rejected pairs; DPO optimizes the SFT policy on those same
preferences; GRPO then reinforces verifiably-correct arithmetic answers using
group-relative advantages — no labels, just a checker function.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 data/generate_data.py   # regenerate the three tiny datasets (deterministic)
python3 src/01_sft.py           # stage 1: supervised fine-tuning
python3 src/02_reward_model.py  # stage 2: reward model
python3 src/03_dpo.py           # stage 3: DPO preference optimization
python3 src/04_grpo_rft.py      # stage 4: GRPO reinforcement fine-tuning
```

Device is auto-detected (CUDA → Apple Silicon MPS → CPU). Checkpoints land in
`outputs/`. Every script prints before/after generations or metrics so the
behavior change is visible, e.g. after SFT + DPO:

```
User: What is overfitting?
Assistant: Overfitting occurs when a model learns the training data too well,
to the point where it performs poorly on new, unseen data.

User: What is 4 + 7?
Assistant: 4 + 7 = 11.
```

(The base model, before fine-tuning, answers "What is 4 + 7?" with "The answer
to this question is a matter of…")

## Results on this hardware (M-series MacBook, MPS)

| Stage | Runtime | Result |
|---|---|---|
| SFT | ~25 s | train loss 2.9 → 1.1; model adopts the User/Assistant format and answers correctly |
| Reward model | ~30 s | **10/10 held-out ranking accuracy**; scores order concise-correct > wrong > rambling |
| DPO | ~25 s | preference accuracy 0.90; rejected-style completions suppressed |
| GRPO | ~4 min | training verifier reward **0.49 → 0.67**; held-out accuracy flat at 0.75 (see below) |

The GRPO result is deliberately reported honestly: the on-policy training reward
climbs steadily (the model gets visibly better at the problems it trains on),
but held-out two-digit arithmetic doesn't improve — at 135M parameters, RL
amplifies behaviors the model can already sample; it doesn't create new
capability from 48 prompts. That asymmetry is one of the most useful things
this repo demonstrates about RFT.

## What each stage demonstrates

**SFT** (`01_sft.py`) — plain next-token cross-entropy on demonstration text.
Fast and effective for format/style, but the model only imitates; it never
learns which of two plausible answers is better.

**Reward model** (`02_reward_model.py`) — swap the LM head for a scalar head and
train on preference pairs with the Bradley–Terry ranking loss. This is the
"human feedback" in RLHF, distilled into a reusable scorer. The script also
prints scores for a concise/rambling/wrong answer triple — instructive because
the RM nails style preferences but struggles to verify arithmetic, which is
exactly why verifiable-reward RFT (stage 4) exists.

**DPO** (`03_dpo.py`) — the modern, stable alternative to PPO-based RLHF: a
closed-form of the same KL-anchored objective, trained directly on preference
pairs. β controls how far the policy may drift from the SFT reference.

**GRPO** (`04_grpo_rft.py`) — reinforcement fine-tuning with verifiable rewards,
the recipe behind reasoning models (DeepSeek-R1 lineage). Samples 8 completions
per prompt, grades them with two reward functions (correct final number,
concise answer), and reinforces completions that beat their group's mean. The
RFT dataset mixes easy single-digit problems with harder two-digit ones so the
policy starts mid-accuracy and has headroom to climb.

## Engineering notes (the bugs worth knowing about)

- **transformers 5.x can leave a newly-added classification head uninitialized
  (NaN)** when loading a base checkpoint into
  `AutoModelForSequenceClassification`. Every forward returns NaN and reward
  training silently "trains" at loss 0. Fix: explicitly
  `torch.nn.init.normal_(model.score.weight, std=0.02)` after loading.
- **TRL defaults `bf16=True`, which NaNs on Apple Silicon MPS.** All four
  configs here pass `bf16=use_bf16()` — bf16 only on CUDA GPUs that support it.
- **Generate from the saved checkpoint, not the trainer's in-memory model** —
  after training, the live model still has gradient-checkpointing wrappers that
  break `generate()`.
- **Verifier design matters.** Grading the *first* number in a completion
  scores "4 + 7 = 11." as wrong (it reads the 4). Grading the *last* number
  matches how the model actually answers. Bad verifier = zero reward variance =
  no learning signal (`frac_reward_zero_std: 1.0` in the logs is the tell).

## Repo layout

```
data/generate_data.py   # deterministic generation of all three datasets
data/sft.jsonl          # 74 instruction/response pairs
data/preferences.jsonl  # 60 prompt/chosen/rejected triples
data/rft_math.jsonl     # 64 math prompts with verifiable answers
src/utils.py            # device pick, prompt format, sampling helpers
src/01_sft.py … 04_grpo_rft.py
docs/index.html         # the interactive explainer (GitHub Pages)
```

## License

MIT
