# focus-dpo: post-training a 1.5B model to suggest one good activity, not seven mediocre ones

Ask a small instruction-tuned model "what should I do with my afternoon?" and you almost always get the same answer: a tidy bulleted list of seven activities, each one a single sentence, none of them connected to anything you actually said. Try meditation. Take a walk. Call a friend. Read a book. Try a new recipe. Work on a hobby. The list is fine. The list is also useless, because the problem with deciding what to do isn't a shortage of options — it's the inability to commit to one.

I wanted to see if I could shift that voice with a small amount of post-training, on a tiny model, on my laptop. The result is **focus-qwen-1.5b-dpo**: a LoRA adapter for Qwen2.5-1.5B-Instruct, trained with DPO on 38 hand-curated preference pairs, with an optional RLAIF expansion path. It tries, when asked what to do, to give one specific activity — concrete, tailored, achievable — and a sentence about why.

This post is about what worked, what didn't, and three things I'd do differently. It's deliberately short on pseudocode — the source repo is the source of truth.

## Why DPO instead of SFT

The naive thing here is supervised fine-tuning on a corpus of "good" activity suggestions. I don't think that works, and I don't think it works for a reason that's easy to miss: the failure mode of small models on this kind of question isn't that they don't know what kind suggestions look like. They do. The failure mode is that they default to a *different* known-good shape — the listicle — which the SFT signal doesn't push back against. Showing them more examples of single-suggestion answers is a weak counterweight to the much larger pretraining and RLHF signal that already taught them comprehensive-list-of-options is the safe play.

DPO encodes the contrast directly. Every preference pair says: *for this prompt, this single tailored suggestion is better than this listicle.* The "rejected" response is the thing the model would have said by default. The training signal is no longer "here's a good answer" — it's "here's why your default is wrong on this kind of input."

For a stylistic objective, that contrast is the entire game.

## The dataset was the project

I budgeted an evening for this and spent maybe 70% of it on the dataset. Forty preference pairs sounds trivial; writing forty preference pairs that actually carry crisp signal is not. Two things made the difference:

**Picking failure modes deliberately.** Each `rejected` response was written to instantiate one of five specific failure patterns: listicle ("you could try X, Y, Z, ..."), vague platitude ("do something that brings you joy!"), brand recommendation ("try Headspace!"), motivational poster ("you've got this!"), or generic self-care ("self-care is so important!"). Mixing in a sixth — a kind, on-topic single suggestion that's just generic enough to apply to anyone — turned out to matter most for shaping what the model wouldn't do. If your `rejected` set is too obviously bad, the model learns to avoid the obvious bad and not much else.

**Writing `chosen` for one rubric, not five.** Early on I tried to make every `chosen` response do everything: name an activity, explain the why, ask a follow-up, account for variants, end on a hopeful note. That produced four-paragraph responses that read like a Medium post. The fix was a hard rule: name one specific activity, then one sentence about why it works, then stop. Pick one. The result is shorter and considerably more useful.

Some examples of the structure that emerged:

- **Geography-based:** "Walk to the closest place you've never been in your own neighborhood..." — a small, defined, finishable destination instead of "go for a walk."
- **Friction-removal:** "Put your shoes on tonight before you go to bed and leave them next to the door." — addresses the actual obstacle, not the abstract goal.
- **Time-bounding:** "Spend exactly five minutes on it today, then stop even if you want to keep going." — gives the user permission to do less than they think they should.
- **Identity-side-stepping:** "Make something deliberately bad today." — removes the performance trap before it forms.

Across 38 examples that pattern is the curriculum. The model isn't memorizing answers; it's learning the *shape* of an answer that takes a state and returns one tailored verb.

## LoRA config: what actually changes

I used LoRA r=16, α=32, on `q_proj` and `v_proj` only — the original LoRA paper's recommendation, and the one that fits comfortably in 36 GB of unified memory next to a frozen reference model. I tried r=64 and `target_modules="all-linear"` early on, and the results were not noticeably better, just slower and harder to serve. For a stylistic objective on a small model, the LoRA capacity isn't the bottleneck. The data is.

One subtle thing: with PEFT + DPO, you don't load a separate reference model. You load the base, attach the adapter to get your *policy*, and TRL temporarily disables the adapter to get the *reference* during the loss computation. This saves ~3 GB and is the only way DPO on a 1.5B model fits in laptop memory comfortably.

β=0.1 is the TRL default and I didn't tune it. With 38 training examples there's no statistical headroom for a hyperparameter sweep; I'd rather invest the same time in 20 better preference pairs.

LR matters more than I expected. A first run at LR 5e-6 (the conservative DPO recommendation) trained for 12 optimizer steps and the loss barely moved from `ln(2) = 0.6931`. The reward accuracy on the eval set ended up *below* random because the only signal that propagated through the few weight updates was the length asymmetry between chosen and rejected. Bumping LR to 2e-5 and running 4 epochs (44 steps) was the difference between "DPO did nothing" and "DPO learned." The conventional wisdom for full fine-tuning isn't load-bearing for LoRA at this scale.

## Eval that's honest about its size

The eval set is 21 pairs. With n=21 your confidence intervals on win-rate are wide enough to drive a truck through, and any honest report has to acknowledge that.

I ran three evals:

1. **DPO implicit reward accuracy** — for each held-out pair, compute `log π_DPO(y|x) - log π_base(y|x)` for both chosen and rejected; check whether the chosen one is higher. This is what TRL reports as `rewards/accuracies` during training. Crucially, it's length-invariant — it doesn't care that chosen responses are longer than rejected ones in raw token count.

2. **Length-normalized logprob accuracy** — the per-token version. This is the metric that *is* affected by length and lexical commonness. The result is much lower than the implicit-reward number, and it's worth understanding why: the rejected responses use stock phrases ("you've got this!", "self-care is important") that have higher per-token probability than the more specific chosen language. DPO has shifted preference, not raw fluency.

3. **Qualitative side-by-sides** — base vs DPO completions on the eval prompts, printed for human inspection. This is the eval I trust most. Numbers can move for boring reasons; reading the actual outputs tells you whether the model is doing what you wanted.

The win-rate eval becomes much stronger with an LLM judge in the loop, but the project works end-to-end *without* an API key — the script generates and saves completions for manual judging.

## RLAIF: scaling without a labeling team

The RLAIF path is what makes this project not just "DPO on 38 pairs." Once the seed dataset and rubric are in place, `scripts/rlaif_generate.py` can extend the dataset using Claude Haiku as the AI feedback model. The structure is:

1. Claude generates 4 candidate responses per prompt, deliberately spanning a quality spectrum (excellent / generic / listicle / vague-platitude).
2. A separate Claude call ranks them against the same 6-point rubric.
3. Best → `chosen`, worst → `rejected`.

The 2-call structure (vs. asking Claude to "generate four responses, then pick the best") matters more than I expected. Single-call generate-and-rank shows a measurable bias toward middle-ranked responses — Claude doesn't want to commit to "this one is clearly worst" while it's also the author. Splitting generation from judging gives noticeably crisper preference signal.

The rubric is the load-bearing piece. Same one for the seed data, the RLAIF judge, and the eval judge. If you change it, you have to change it in three places — but you also force yourself to think about what you actually want, which I think is the right kind of friction.

## Three things that surprised me

> _TODO: fill in after the actual training run completes — leave honest, not retconned_

1. _(reserved)_
2. _(reserved)_
3. _(reserved)_

## What I'd do differently

- **More categories, fewer pairs per category.** Coverage matters more than depth at this size — the rubric generalizes, the topic doesn't.
- **A "soft no" category.** Some prompts don't have a good single activity (someone in a real crisis, someone asking a logistics question that isn't an emotional state). The model should learn to gracefully not-suggest, and right now it always suggests.
- **Try ORPO or SimPO.** DPO needs a reference model in memory. ORPO doesn't, which means a 7B model becomes runnable on the same hardware. For a stylistic objective at this scale, the reference-free methods may dominate.

## Try it

Local-only project; clone, `uv sync`, `python -m src.train` (~4 min on M3 Pro). The README has the eval table and reproduction steps.

If you find a category the model whiffs on — especially one where it returns a listicle when it shouldn't — those are the failure cases worth adding to the dataset.
