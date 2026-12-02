"""Shared helpers: device selection, data loading, prompt formatting, sampling."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M"

DEMO_PROMPTS = ["What is overfitting?", "What is 4 + 7?", "Name three fruits."]


def get_device():
    """Prefer CUDA, then Apple Silicon MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def use_bf16():
    """bf16 only on CUDA GPUs that support it; TRL defaults it on everywhere,
    which produces NaN losses on Apple Silicon MPS."""
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def to_chat(prompt, response=None, eos=""):
    """Single canonical chat format used by every stage."""
    text = f"User: {prompt}\nAssistant:"
    if response is not None:
        text += f" {response}{eos}"
    return text


@torch.no_grad()
def sample(model, tokenizer, prompt, max_new_tokens=48):
    """Greedy completion for a user prompt, truncated at the next fake turn."""
    device = next(model.parameters()).device
    inputs = tokenizer(to_chat(prompt), return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    completion = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    completion = completion.split("\nUser:")[0]
    return completion.split("\n\n")[0].strip()


def show_samples(model, tokenizer, title):
    print(f"\n--- {title} ---")
    for prompt in DEMO_PROMPTS:
        print(f"  User: {prompt}")
        print(f"  Assistant: {sample(model, tokenizer, prompt)}\n")
