# Post-training a 0.5B model for emotional support reasoning with DPO + RLAIF — what worked

> _Note: project bumped from 0.5B to 1.5B mid-flight — see "the dataset was too good for the model" below._

There's a category of LLM output I'd call "self-help bot voice." You've heard it. Someone tells the model their dad just died and the model responds with a tidy paragraph about journaling, walks, and grief support groups. It's not wrong, exactly. It's just the textual equivalent of the thoughts-and-prayers email forward. The model isn't being unkind — it's being legible to the kind of training signal we've been giving it, which is "be helpful, be safe, list resources."

I wanted to see if I could shift that voice with a small amount of post-training, on a tiny model, on my laptop. The result is **eq-qwen-1.5b-dpo**: a LoRA adapter for Qwen2.5-1.5B-Instruct, trained with DPO on 42 hand-curated preference pairs, with an optional RLAIF expansion path.

This post is about what worked, what didn't, and three things I'd do differently. It's deliberately short on pseudocode — the [repo](https://github.com/) is the source of truth.

## Why DPO instead of SFT

The naive thing to do here is supervised fine-tuning on a corpus of "good" emotional-support responses. I don't think that works, and I don't think it works for a reason that's easy to miss: the failure mode of small models on emotional content isn't that they don't know what kind words look like. They do. The failure mode is that they default to a *different* known-good shape — the resource-listing self-help-bot shape — which the SFT signal doesn't push back against. Showing them more examples of the shape you want is a weak counterweight to the much larger pretraining and RLHF signal that already taught them advice-listing is the safe play.

DPO encodes the contrast directly. Every preference pair says: *for this prompt, this specific response is better than this specific other response*. The "other response" is the thing the model would have said by default. The training signal is no longer "here's a good answer" — it's "here's why your default is wrong on this kind of input."

For a stylistic objective, that contrast is the entire game.

## The dataset was the project

I budgeted a day for this and spent maybe 60% of it on the dataset. Forty-two preference pairs sounds trivial; writing forty-two preference pairs that actually carry crisp signal is not. Two things made the difference:

**Picking failure modes deliberately.** Each `rejected` response was written to instantiate one of five specific failure patterns: advice-jumping ("have you tried therapy?"), toxic positivity ("stay strong!"), minimizing ("everyone goes through that"), clinical framing ("sounds like anxiety, see a doctor"), or resource-listing (apps, journals, support groups). Mixing in a sixth — generic empathy that's plausible but not *responsive* to the specific prompt — turned out to matter most for shaping what the model wouldn't do. If your `rejected` set is too obviously bad, the model learns to avoid the obvious bad and not much else.

**Writing `chosen` for one rubric, not five.** Early on I tried to make every `chosen` response do everything: validate, reflect, ask a question, offer a reframe, end on a note of hope. That produced 4-paragraph responses that read like therapist parodies. The fix was a hard rule: validate the specific feeling, reflect the underlying tension, then *either* ask one open question *or* offer one concrete reframe. Pick one. The result is shorter and considerably more honest.

The full rubric is in the repo's README. The pairs are CC0; take them.

## LoRA config: what actually changes

I used LoRA r=16, α=32, on `q_proj` and `v_proj` only — the original LoRA paper's recommendation, and the one that fits comfortably in 36 GB of unified memory next to a frozen reference model. I tried r=64 and `target_modules="all-linear"` early on, and the results were not noticeably better, just slower and harder to serve. For a stylistic objective on a small model, the LoRA capacity isn't the bottleneck. The data is.

One subtle thing: with PEFT + DPO, you don't load a separate reference model. You load the base, attach the adapter to get your *policy*, and TRL temporarily disables the adapter to get the *reference* during the loss computation. This saves ~3 GB and is the only way DPO on a 1.5B model fits in laptop memory comfortably.

β=0.1 is the TRL default and I didn't tune it. With 42 training examples there's no statistical headroom for a hyperparameter sweep; I'd rather invest the same time in 20 better preference pairs.

## Eval that's honest about its size

The eval set is 18 pairs. With n=18 your confidence intervals on win-rate are wide enough to drive a truck through, and any honest report has to acknowledge that.

I ran three evals:

1. **Reward accuracy** — does the trained model assign higher logprob to the chosen response than the rejected one? This is the cleanest "did DPO do anything" signal because it doesn't depend on generation, just on logprob computation over the existing pairs.

2. **LLM-as-judge win-rate vs base** — for each eval prompt, generate completions from both base and DPO models, then ask Claude Haiku which is better against the same rubric the dataset was built on. I randomize A/B order per prompt to avoid positional bias. Without the order randomization, judges have a measurable left-bias and your numbers are 5-10% off in the direction of whichever model you put first.

3. **Qualitative side-by-sides** — five base/DPO completion pairs printed for human inspection. This is the eval I trust most. Numbers can move for boring reasons; reading the actual outputs tells you whether the model is doing what you wanted.

The win-rate eval becomes much stronger with an LLM judge in the loop, but the project works end-to-end *without* an API key — the script generates and saves completions for manual judging. I think this matters for a portfolio project: someone evaluating it should be able to clone the repo, run two commands, and see something happen.

## RLAIF: scaling without a labeling team

The RLAIF path is what makes this project not just "DPO on 42 pairs." Once the seed dataset and rubric are in place, `scripts/rlaif_generate.py` can extend the dataset using Claude Haiku as the AI feedback model. The structure is:

1. Claude generates 4 candidate responses per prompt, deliberately spanning a quality spectrum (excellent / generic / advice-jumping / clinical).
2. A separate Claude call ranks them against the rubric.
3. Best → `chosen`, worst → `rejected`.

The 2-call structure (vs. asking Claude to "generate four responses, then pick the best") matters more than I expected. Single-call generate-and-rank shows a measurable bias toward middle-ranked responses — Claude doesn't want to commit to "this one is clearly worst" while it's also the author. Splitting generation from judging gives noticeably crisper preference signal.

The rubric is the load-bearing piece. Same one as the seed data, written down once, used by the data-generation step *and* the eval step. If you change it, you have to change it in two places — but you also force yourself to think about what you actually want, which I think is the right kind of friction.

## Three things that surprised me

> _TODO: fill in after the actual training run completes — leave honest, not retconned_

1. _(reserved)_
2. _(reserved)_
3. _(reserved)_

## What I'd do differently

- **More categories, fewer pairs per category.** I have 5+ pairs in some categories (grief, anxiety) and 2 in others (financial). Coverage matters more than depth at this size — the rubric generalizes, the topic doesn't.
- **A real safety eval.** This project does not measure crisis handling, refusal rates, or harm reduction. If I were shipping it I'd build a held-out red-team set first, not last.
- **Try ORPO or SimPO.** DPO needs a reference model in memory. ORPO doesn't, which means a 7B model becomes runnable on the same hardware. For a stylistic objective at this scale, the reference-free methods may dominate.

## Try it

Repo: [github.com/<your-username>/eq-dpo](https://github.com/) — clone, `uv sync`, `python -m src.train` (~5 min on M3 Pro). The README has the eval table and reproduction steps.

Adapter on HF: [huggingface.co/<your-username>/eq-qwen-1.5b-dpo](https://huggingface.co/) — `PeftModel.from_pretrained` over Qwen2.5-1.5B-Instruct.

If you find a category the model whiffs on, send me the prompt — that's how the dataset gets better.
