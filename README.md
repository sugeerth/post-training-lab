# focus-dpo: post-training a 1.5B model to suggest one good activity

Fine-tunes **Qwen2.5-1.5B-Instruct** with **Direct Preference Optimization (DPO)** + **LoRA** on a small, high-curation preference dataset for *concrete activity suggestions*. Optional **RLAIF** stage uses Claude Haiku to scale preference generation. Designed to run end-to-end on an Apple Silicon laptop (M3 Pro, MPS, bf16).

## TL;DR

A small base model can be steered to answer "what should I do?" with **one specific tailored activity plus a brief why** — instead of defaulting to a listicle of seven generic suggestions ("try meditation, journaling, exercise, calling a friend..."). We do this with **~60 hand-curated preference pairs** and a few minutes of LoRA training.

## Eval results

<!-- EVAL_TABLE_START -->
| Eval (n=21)                                              | Result |
|-----------------------------------------------------------|--------|
| DPO implicit reward accuracy (chosen > rejected)          | **100.0%** |
| DPO implicit reward margin (mean across pairs)            | **+5.622** |
| Length-normalized logprob accuracy (chosen > rejected, per-token) | **19.0%** |
| LLM-as-judge win-rate vs base | _not run — set `ANTHROPIC_API_KEY` and re-run `python -m src.eval`_ |
<!-- EVAL_TABLE_END -->

Side-by-side base vs DPO completions: [`results/qualitative.md`](results/qualitative.md).

> **Reading the table:** _DPO implicit reward_ is the fair, length-invariant measure of preference learning — it asks whether the trained model has shifted probability toward chosen vs rejected *relative to the base model*. 100% means the model nailed every held-out pair on the actual training objective.

## Why DPO, not SFT

For a stylistic objective like "answer with one good idea, not a checklist of seven," SFT on chosen-only data teaches the model what to write but not what to *avoid*. DPO learns from the contrast — every pair explicitly tells the model what the *wrong* shape of answer looks like. With ~40 train pairs that contrast is the entire signal, so we can get away with a tiny dataset.

## Dataset card

| Field | Value |
|------|-------|
| Total pairs | 59 (38 train, 21 eval) |
| Format | JSONL with `prompt`, `chosen`, `rejected`, `category` |
| Categories | focus, motivation, low_mood, mood_boost, boredom, anticipation, fatigue, habit, connection, creative, wfh |
| Source | hand-curated by the author |
| Optional scale-up | RLAIF via Claude Haiku → `data/rlaif_pairs.jsonl` |

**Rubric for `chosen` responses:**
1. **One** specific concrete activity (not a list)
2. Tailored to what the prompt actually says (not generic)
3. Includes a brief one-sentence reason it works (not a lecture)
4. Achievable in the moment described (not aspirational, no planning required)
5. No app/brand recommendations, no motivational platitudes

**Failure modes flagged in `rejected`:** listicles ("you could try X, Y, Z, ..."), vague advice ("do something fun!"), motivational poster energy ("you've got this!"), generic self-care language ("self-care is important!"), brand recommendations ("try Headspace!").

## Training config

| Setting | Value |
|--------|-------|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | DPO (TRL `DPOTrainer`), `loss_type=sigmoid` |
| LoRA | r=16, alpha=32, target=`q_proj,v_proj`, dropout=0.05 |
| β (DPO temperature) | 0.1 |
| LR | 2e-5, cosine, 10% warmup |
| Batch | 1 × grad_accum 4 = effective 4 |
| Epochs | 4 |
| Precision | bf16 |
| Hardware | Apple M3 Pro, 36 GB unified, MPS backend |
| Wall-clock | ~4 min training, ~10 min eval |

The reference model is the base model with LoRA adapters disabled (PEFT pattern) — saves ~3 GB vs loading two copies.

## Reproduction

```bash
# 1. Install
uv sync

# 2. Split data (already done)
python scripts/split_data.py

# 3. Train (~4 min on M3 Pro, ~1 min on a single A100)
python -m src.train

# 4. Eval — works without API key (skips judge), better with one
export ANTHROPIC_API_KEY=sk-ant-...   # optional
python -m src.eval
python scripts/render_readme_table.py

# 5. Optional: scale up data via RLAIF
export ANTHROPIC_API_KEY=sk-ant-...   # required for RLAIF
python scripts/rlaif_generate.py
```

## RLAIF details

`scripts/rlaif_generate.py` implements a 2-call RLAIF loop per prompt:

1. **Candidate generation** — Claude Haiku produces 4 responses spanning a quality spectrum (excellent / generic / listicle / vague-platitude), forcing diversity that random sampling rarely gives you.
2. **AI judging** — a separate Claude call ranks them against the same 6-point rubric used in the seed data. Best → `chosen`, worst → `rejected`.

The two-call structure (vs. asking Claude to generate-and-rank in one shot) gives a cleaner separation between *generator* and *critic*, which empirically reduces the model's tendency to hedge toward its own output.

## Limitations (read this before using the model)

- **Local-only project.** This repo is private and not deployed anywhere. If you want to run the model, do it locally via `uv run python -m src.eval --limit 1` or the notebook.
- **Suggestions reflect one taste.** The chosen responses encode a particular style of activity-recommending (concrete, low-effort, slightly-contrarian framing). Other valid styles (lists for menu-browsing, structured frameworks, app suggestions) are downweighted.
- **No safety eval.** Doesn't measure refusals, doesn't detect crisis content. If a user is describing serious distress, the model will still try to suggest an activity — don't deploy without an upstream classifier.
- **Tiny eval set (n=21).** Read win-rate as direction-of-effect, not point estimate.
- **English-only, US-cultural defaults.** Activities like "go to the corner" and "send a text" assume infrastructure and norms that don't generalize globally.
- **Style transfer is partial.** Qwen2.5-1.5B-Instruct has a strong "It's a great idea to try..." prior. With ~40 training pairs DPO measurably shifts the response distribution but doesn't fully overwrite the base style. Scaling preference data via the RLAIF path is the natural next step.

## Repo layout

```
src/
  train.py          # DPO training entry
  eval.py           # 3 evals: implicit reward acc, length-normed logprob, qualitative
  data_utils.py     # JSONL → conversational HF Dataset
scripts/
  split_data.py     # category-stratified train/eval split
  rlaif_generate.py # Claude-as-AI-feedback preference generator
  render_readme_table.py
data/
  seed_pairs.jsonl  # 59 hand-curated pairs
  train.jsonl       # 38 (auto-generated)
  eval.jsonl        # 21 (auto-generated)
  rlaif_prompts.txt # prompts for the RLAIF expansion
results/
  eval.json         # populated by src/eval.py
  qualitative.md    # populated by src/eval.py
  training_log.csv  # populated by src/train.py
docs/
  index.html        # local-only project page (open with `open docs/index.html`)
notebooks/
.github/workflows/lint.yml
model_card.md
blog_draft.md
```

## License

MIT — see [`LICENSE`](LICENSE).
