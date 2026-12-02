"""Stage 4 - Reinforcement fine-tuning (RFT) with GRPO.

No human labels here: the model samples several answers per math prompt and a
verifier program rewards the correct (and concise) ones. GRPO reinforces
completions that score above their group's average - the recipe behind
reasoning models. Reports verifier accuracy on held-out prompts before and
after training.

Run:  python3 src/04_grpo_rft.py   (uses the DPO checkpoint, else SFT)
"""

import argparse
import re

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from utils import DATA, OUTPUTS, get_device, load_jsonl, sample, to_chat, use_bf16


def last_number(text):
    """The model answers in its SFT style ("4 + 7 = 11."), so grade the LAST
    number — the first one is just the restated question."""
    numbers = re.findall(r"-?\d+", text)
    return numbers[-1] if numbers else None


def reward_correct(completions, answer, **kwargs):
    """1.0 if the last number in the completion is the right answer."""
    return [1.0 if last_number(c) == a else 0.0 for c, a in zip(completions, answer)]


def reward_concise(completions, **kwargs):
    """Small bonus for answering in a few words instead of rambling."""
    return [0.25 if len(c.split()) <= 3 else 0.0 for c in completions]


def verifier_accuracy(model, tokenizer, rows):
    hits = sum(last_number(sample(model, tokenizer, r["prompt"], max_new_tokens=16)) == r["answer"] for r in rows)
    return hits / len(rows)


def main():
    default_model = OUTPUTS / "dpo" if (OUTPUTS / "dpo").exists() else OUTPUTS / "sft"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(default_model))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    rows = load_jsonl(DATA / "rft_math.jsonl")
    train_rows, eval_rows = rows[:-16], rows[-16:]
    dataset = Dataset.from_list(
        [{"prompt": to_chat(r["prompt"]), "answer": r["answer"]} for r in train_rows]
    )
    print(f"{len(dataset)} train prompts, {len(eval_rows)} eval prompts")

    acc_before = verifier_accuracy(model, tokenizer, eval_rows)
    print(f"verifier accuracy before RFT: {acc_before:.2f}")

    config = GRPOConfig(
        output_dir=str(OUTPUTS / "grpo"),
        max_steps=args.steps,
        learning_rate=args.lr,
        per_device_train_batch_size=16,
        num_generations=8,
        max_completion_length=16,
        temperature=1.0,
        beta=0.04,
        bf16=use_bf16(),
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_correct, reward_concise],
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    trainer.save_model(str(OUTPUTS / "grpo"))
    tokenizer.save_pretrained(str(OUTPUTS / "grpo"))
    print(f"saved -> {OUTPUTS / 'grpo'}")

    # Reload from disk: the trainer's in-memory model still has train-mode
    # wrappers (gradient checkpointing) that break generation.
    model = AutoModelForCausalLM.from_pretrained(str(OUTPUTS / "grpo")).to(device)
    acc_after = verifier_accuracy(model, tokenizer, eval_rows)
    print(f"\nverifier accuracy: {acc_before:.2f} -> {acc_after:.2f}")


if __name__ == "__main__":
    main()
