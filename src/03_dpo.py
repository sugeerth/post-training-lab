"""Stage 3 - Preference optimization with DPO (the RLHF step).

Starting from the SFT checkpoint, optimize the policy directly on the same
preference pairs the reward model saw: raise the likelihood of chosen answers
relative to rejected ones, with an implicit KL anchor to the SFT reference
model (beta). Same objective family as PPO-based RLHF, without the separate
reward-model + rollout machinery.

Run:  python3 src/03_dpo.py   (requires src/01_sft.py to have been run first)
"""

import argparse

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from utils import DATA, OUTPUTS, get_device, load_jsonl, show_samples, to_chat, use_bf16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(OUTPUTS / "sft"))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    rows = load_jsonl(DATA / "preferences.jsonl")
    dataset = Dataset.from_list(
        [
            {
                "prompt": to_chat(r["prompt"]),
                "chosen": " " + r["chosen"] + tokenizer.eos_token,
                "rejected": " " + r["rejected"] + tokenizer.eos_token,
            }
            for r in rows
        ]
    )
    print(f"{len(dataset)} preference pairs")

    config = DPOConfig(
        output_dir=str(OUTPUTS / "dpo"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        learning_rate=args.lr,
        beta=args.beta,
        max_length=192,
        bf16=use_bf16(),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    trainer = DPOTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    trainer.save_model(str(OUTPUTS / "dpo"))
    tokenizer.save_pretrained(str(OUTPUTS / "dpo"))
    print(f"saved -> {OUTPUTS / 'dpo'}")

    # Reload from disk: the trainer's in-memory model still has train-mode
    # wrappers (gradient checkpointing) that break generation.
    model = AutoModelForCausalLM.from_pretrained(str(OUTPUTS / "dpo")).to(device)
    show_samples(model, tokenizer, "after DPO")


if __name__ == "__main__":
    main()
