---
license: mit
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - dpo
  - rlaif
  - lora
  - activity-suggestions
  - peft
library_name: peft
pipeline_tag: text-generation
---

# focus-qwen-1.5b-dpo

LoRA adapter for **Qwen/Qwen2.5-1.5B-Instruct**, fine-tuned with Direct Preference Optimization (DPO) on ~38 hand-curated activity-suggestion preference pairs. Optional Reinforcement Learning from AI Feedback (RLAIF) loop scales the preference set using Claude Haiku as the AI feedback model.

This adapter is currently used in a local-only project; it is documented here for reference.

## What this model does

Given a user message describing a state, mood, or stuck point ("I've been doomscrolling all morning", "I have a free Saturday and no idea what to do", "I want to feel happier today"), the model responds with:

1. **One** specific, concrete, achievable activity tailored to what the person actually said.
2. A brief one-sentence reason it works.

Not lists. Not platitudes. Not app recommendations.

## What this model does *not* do

- It is **not** a productivity coach, life coach, or therapist.
- It does **not** detect or escalate crisis content. If someone describes a mental-health emergency, the model will still try to suggest an activity. Do not deploy without an upstream classifier and human escalation path.
- It will sometimes still default to listicle answers on edge-case prompts; DPO shapes preference, not certainty.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-1.5B-Instruct"
adapter = "<your-hf-username>/focus-qwen-1.5b-dpo"

tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, adapter)

system = ("You suggest activities. When someone describes a state, mood, situation, or stuck point, "
          "respond with ONE specific, concrete, achievable activity tailored to what they actually said, "
          "plus a brief one-sentence reason it works. Be efficient. Do not list multiple options, "
          "do not lecture, do not suggest apps or generic self-care. Specific over comprehensive.")

msgs = [{"role": "system", "content": system},
        {"role": "user", "content": "I've been doomscrolling all morning and I can't focus on anything."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.05)
print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## Training data

- **59 hand-curated preference pairs**, split 38 train / 21 eval, stratified by 11 situation categories.
- Each pair: `prompt` (a description of a state or stuck point), `chosen` (one specific activity with a brief why), `rejected` (one of: listicle, vague platitude, brand recommendation, motivational poster, generic self-care).
- Optional: extend via `scripts/rlaif_generate.py` which uses Claude Haiku to generate + judge candidate responses.

The training data and rubric are developed in a private repository; the rubric is reproduced in full above (see "What this model does").

## Training config

| Hyperparameter | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Training method | DPO (TRL `DPOTrainer`) |
| Adapter | LoRA r=16, α=32, target=`q_proj,v_proj`, dropout=0.05 |
| β | 0.1 |
| LR | 2e-5, cosine schedule, 10% warmup |
| Effective batch | 4 (per_device=1, grad_accum=4) |
| Epochs | 4 |
| Precision | bf16 |
| Hardware | Apple M3 Pro (MPS), 36 GB unified memory |

## Limitations & responsible use

- **English-only, US-cultural defaults.** Suggestions like "walk to the corner" and "go to the closest cafe" assume infrastructure and norms that don't generalize globally.
- **Tiny eval set (n=21).** Read win-rate as direction-of-effect, not point estimate.
- **One school of activity-suggesting encoded.** The rubric prefers contrarian-but-concrete framing. Users who want a menu of options may find the single-suggestion output frustrating.
- **No safety/refusal eval.** Do not ship without independent safety testing.
- **Crisis content out of scope.** Route prompts containing self-harm, suicidal ideation, abuse, or medical emergency to human escalation, not to this model.

## License

MIT.
