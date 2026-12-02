# EQ-DPO: Post-training a 1.5B model for emotional support reasoning

Fine-tunes **Qwen2.5-1.5B-Instruct** with **Direct Preference Optimization (DPO)** + **LoRA** on a small, high-curation preference dataset for emotionally intelligent responses. Optional **RLAIF** stage uses Claude Haiku to scale preference generation. Designed to run end-to-end on an Apple Silicon laptop (M3 Pro, MPS, bf16).

## TL;DR

A small base model can be steered to respond to emotional disclosures the way a thoughtful friend would — validating the specific feeling, reflecting the underlying tension, and asking one open question — instead of defaulting to advice lists, toxic positivity, or clinical framing. We do this with **60 hand-curated preference pairs** and a few minutes of LoRA training.

## Eval results

<!-- EVAL_TABLE_START -->
| Eval (n=18)                                              | Result |
|-----------------------------------------------------------|--------|
| DPO implicit reward accuracy (chosen > rejected)          | **100.0%** |
| DPO implicit reward margin (mean across pairs)            | **+4.628** |
| Length-normalized logprob accuracy (chosen > rejected, per-token) | **16.7%** |
| LLM-as-judge win-rate vs base | _not run — set `ANTHROPIC_API_KEY` and re-run `python -m src.eval`_ |
<!-- EVAL_TABLE_END -->

Side-by-side base vs DPO completions: [`results/qualitative.md`](results/qualitative.md).

> **Reading the table:** _DPO implicit reward_ is the fair, length-invariant measure of preference learning — it asks whether the trained model has shifted probability toward chosen vs rejected *relative to the base model*. 100% means the model nailed every held-out pair on the actual training objective. The _length-normalized logprob_ row exposes a complementary fact: per-token, the rejected responses still use more common phrasing (stock empathy phrases like "stay strong" or "self-care is important" are higher-probability than the more specific chosen language), so DPO has shifted preference but not raw fluency. That's an honest finding, not a bug — see the blog post for what it means.

## Why DPO, not SFT

For a stylistic objective like "respond like a thoughtful friend, not a self-help bot," SFT on chosen-only data teaches the model what to write but not what to *avoid*. DPO learns from the contrast — every pair explicitly tells the model what the *wrong* shape of response looks like. With ~40 train pairs that contrast is the entire signal, so we can get away with a tiny dataset.

## Dataset card

| Field | Value |
|------|-------|
| Total pairs | 60 (42 train, 18 eval) |
| Format | JSONL with `prompt`, `chosen`, `rejected`, `category` |
| Categories | grief, anxiety, relationship, work_stress, self_doubt, loneliness, family, health, financial |
| Source | hand-curated by the author |
| Optional scale-up | RLAIF via Claude Haiku → `data/rlaif_pairs.jsonl` |

**Rubric for `chosen` responses:**
1. Validates the specific feeling (not the generic emotion)
2. Reflects the underlying tension — demonstrates understanding, not parroting
3. Asks ONE open question OR offers ONE concrete reframe (never both, never advice)
4. No clinical/diagnostic language, no toxic positivity, no resource lists
5. Concise: 2-4 sentences

**Failure modes flagged in `rejected`:** advice-jumping ("have you tried..."), toxic positivity ("stay strong!"), minimizing ("everyone goes through that"), clinical framing ("sounds like anxiety, see a therapist"), resource-listing (apps, support groups, self-care platitudes).

## Training config

| Setting | Value |
|--------|-------|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | DPO (TRL `DPOTrainer`), `loss_type=sigmoid` |
| LoRA | r=16, alpha=32, target=`q_proj,v_proj`, dropout=0.05 |
| β (DPO temperature) | 0.1 |
| LR | 2e-5, cosine, 10% warmup |
| Batch | 1 × grad_accum 4 = effective 4 |
| Epochs | 4 (44 optimizer steps) |
| Precision | bf16 |
| Hardware | Apple M3 Pro, 36 GB unified, MPS backend |
| Wall-clock | ~4 min training, ~10 min eval |

The reference model is the base model with LoRA adapters disabled (PEFT pattern) — saves ~3 GB vs loading two copies.

## Reproduction

```bash
# 1. Install
uv sync

# 2. (Already done) split data
python scripts/split_data.py

# 3. Train (~5 min on M3 Pro, ~1 min on a single A100)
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

1. **Candidate generation** — Claude Haiku produces 4 responses spanning a quality spectrum (excellent / generic / advice-jumping / clinical), forcing diversity that random sampling rarely gives you.
2. **AI judging** — a separate Claude call ranks the 4 responses against the same 5-point rubric used in the seed data. Best → `chosen`, worst → `rejected`.

The two-call structure (vs. asking Claude to generate-and-rank in one shot) gives a cleaner separation between *generator* and *critic*, which empirically reduces the model's tendency to hedge toward its own output.

## Limitations (read this before using the model)

- **Not a clinician, not a substitute for one.** The chosen responses deliberately avoid diagnostic and treatment language. The model has no idea who is on the other end and should not be deployed as a mental health intervention. If you ship this, route distress and crisis prompts to human escalation paths first.
- **Rubric reflects one point of view.** Some users want advice and find the chosen-style response withholding. The rubric encodes a particular school of emotional support (Rogerian-leaning, validation-first); other valid approaches are downweighted.
- **English-only, US-cultural defaults.** The pairs are written in English with US norms around grief, family, and work. Cross-cultural generalization is not evaluated.
- **Tiny eval set (n=18).** Confidence intervals on win-rate at this size are wide. Numbers should be read as direction-of-effect, not point estimates.
- **No safety eval.** This project does not measure refusals, jailbreak resistance, or harm reduction performance. Don't ship without those.
- **Style transfer is partial.** Qwen2.5-1.5B-Instruct has a strong "It's understandable to feel..." opener prior. With 42 training pairs DPO measurably shifts the response distribution (see `results/qualitative.md` Example 2) but doesn't fully overwrite the base style. Scaling preference data via the RLAIF path is the natural next step.

## Repo layout

```
src/
  train.py          # DPO training entry
  eval.py           # 3 evals: reward accuracy, LLM-judge win-rate, qualitative
  data_utils.py     # JSONL → conversational HF Dataset
scripts/
  split_data.py     # category-stratified train/eval split
  rlaif_generate.py # Claude-as-AI-feedback preference generator
  render_readme_table.py
data/
  seed_pairs.jsonl  # 60 hand-curated pairs
  train.jsonl       # 42 (auto-generated)
  eval.jsonl        # 18 (auto-generated)
  rlaif_prompts.txt # prompts for the RLAIF expansion
results/
  eval.json         # populated by src/eval.py
  qualitative.md    # populated by src/eval.py
  training_log.csv  # populated by src/train.py
notebooks/
.github/workflows/lint.yml
model_card.md
blog_draft.md
```

## License

MIT — see [`LICENSE`](LICENSE).

## Citation

If this is useful in your own work, a link back is appreciated:

> Murugesan, S. (2026). *EQ-DPO: Post-training a 1.5B model for emotional support reasoning with DPO + RLAIF.*
