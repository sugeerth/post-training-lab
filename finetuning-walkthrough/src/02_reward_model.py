"""Stage 2 - Reward model.

Train a scalar scorer on human-style preference pairs (chosen vs rejected
response for the same prompt) via the Bradley-Terry ranking loss. This is the
"HF" in RLHF: the reward model is a stand-in for human judgment. Reports
held-out ranking accuracy and prints scores for a good, a rambling, and a
wrong answer.

Run:  python3 src/02_reward_model.py   (needs data/, not the SFT checkpoint)
"""

import argparse

import torch
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

from utils import BASE_MODEL, DATA, OUTPUTS, get_device, load_jsonl, to_chat, use_bf16


@torch.no_grad()
def score(model, tokenizer, text):
    device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt").to(device)
    return model(**inputs).logits[0, 0].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    print(f"device: {get_device()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1)
    model.config.pad_token_id = tokenizer.pad_token_id
    # transformers 5.x can leave the brand-new scoring head uninitialized (NaN);
    # give it a proper random init before training.
    torch.nn.init.normal_(model.score.weight, std=0.02)

    rows = load_jsonl(DATA / "preferences.jsonl")
    pairs = [
        {"chosen": to_chat(r["prompt"], r["chosen"]), "rejected": to_chat(r["prompt"], r["rejected"])}
        for r in rows
    ]
    train_pairs, eval_pairs = pairs[:-10], pairs[-10:]
    train_dataset = Dataset.from_list(train_pairs)
    print(f"{len(train_pairs)} train pairs, {len(eval_pairs)} eval pairs")

    config = RewardConfig(
        output_dir=str(OUTPUTS / "reward_model"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        learning_rate=args.lr,
        max_length=192,
        bf16=use_bf16(),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    trainer = RewardTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    model.eval()
    hits = sum(score(model, tokenizer, p["chosen"]) > score(model, tokenizer, p["rejected"]) for p in eval_pairs)
    print(f"\nheld-out ranking accuracy: {hits}/{len(eval_pairs)}")

    trainer.save_model(str(OUTPUTS / "reward_model"))
    tokenizer.save_pretrained(str(OUTPUTS / "reward_model"))
    print(f"saved -> {OUTPUTS / 'reward_model'}")

    prompt = "What is 4 + 7?"
    candidates = {
        "concise correct": "4 + 7 = 11.",
        "rambling": "Well, that is a big question and it depends on many factors, but 4 + 7 = 11.",
        "wrong": "4 + 7 = 13.",
    }
    print("\n--- reward scores ---")
    for label, answer in candidates.items():
        print(f"  {label:16s} {score(model, tokenizer, to_chat(prompt, answer)):+.2f}")


if __name__ == "__main__":
    main()
