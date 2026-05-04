---
license: mit
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - dpo
  - rlaif
  - lora
  - emotional-support
  - peft
library_name: peft
pipeline_tag: text-generation
---

# eq-qwen-1.5b-dpo

LoRA adapter for **Qwen/Qwen2.5-1.5B-Instruct**, fine-tuned with Direct Preference Optimization (DPO) on 42 hand-curated emotional-support preference pairs. Optional Reinforcement Learning from AI Feedback (RLAIF) loop scales the preference set using Claude Haiku as the AI feedback model.

## What this model does

Given a user message describing an emotional difficulty (grief, anxiety, relationship strain, work stress, self-doubt, loneliness, family conflict), the model responds in a way that:

1. Validates the specific feeling rather than the generic emotion.
2. Reflects the underlying tension to demonstrate understanding.
3. Either asks one open question or offers one concrete reframe.
4. Avoids clinical/diagnostic language, advice-listing, and toxic positivity.

## What this model does *not* do

- It is **not** a mental health intervention, clinical tool, or therapist replacement.
- It is **not** trained to detect or escalate crisis content (self-harm, suicidality, abuse). Do not deploy without an upstream classifier and human escalation path.
- It will sometimes still default to advice-giving on edge-case prompts; DPO shapes preference, not certainty.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-1.5B-Instruct"
adapter = "<your-hf-username>/eq-qwen-1.5b-dpo"

tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, adapter)

system = ("You are an emotionally intelligent listener. When someone shares a difficulty, "
          "validate the specific feeling, reflect the underlying tension you hear, and either "
          "ask one open question or offer one concrete reframe. Be concise. Do not give advice, "
          "list resources, or use clinical language.")

msgs = [{"role": "system", "content": system},
        {"role": "user", "content": "I haven't been able to cry since my dad died and I'm starting to wonder if something is broken in me."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.05)
print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## Training data

- **60 hand-curated preference pairs**, split 42 train / 18 eval, stratified by 9 emotional categories.
- Each pair: `prompt` (user message), `chosen` (rubric-aligned response), `rejected` (one of: advice-jumping, toxic positivity, minimizing, clinical, resource-listing).
- Optional: extend via `scripts/rlaif_generate.py` which uses Claude Haiku to generate + judge candidate responses.

Training data and rubric were developed in a private repository; the rubric used to construct the pairs is reproduced in full above (see "What this model does"). The dataset itself is not redistributed.

## Training config

| Hyperparameter | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Training method | DPO (TRL `DPOTrainer`) |
| Adapter | LoRA r=16, α=32, target=`q_proj,v_proj`, dropout=0.05 |
| β | 0.1 |
| LR | 5e-6, cosine schedule, 10% warmup |
| Effective batch | 8 (per_device=1, grad_accum=8) |
| Epochs | 2 |
| Precision | bf16 |
| Hardware | Apple M3 Pro (MPS), 36 GB unified memory |

## Eval

See `results/eval.json` and `results/qualitative.md` in the source repo. Evaluation:

1. **Reward accuracy** — fraction of held-out pairs where the DPO model assigns higher logprob to the chosen response than the rejected response.
2. **LLM-as-judge win-rate vs base** — Claude Haiku ranks DPO completion vs base completion on the same prompts, with positions randomized to avoid order bias.
3. **Qualitative** — 5 base-vs-DPO side-by-sides for human inspection.

## Limitations & responsible use

- **English-only, US-cultural defaults.** Generalization to other languages/cultures is not evaluated.
- **Tiny eval set (n=18).** Read win-rate as direction-of-effect, not point estimate.
- **One school of emotional support encoded.** The rubric prefers Rogerian-style validation-first responses. Users who want directive advice may find the model withholding.
- **No safety/refusal eval.** Do not ship without independent safety testing.
- **Crisis content is out of scope.** Route prompts containing self-harm, suicidal ideation, abuse, or medical emergency to human escalation, not to this model.

## License

MIT.
