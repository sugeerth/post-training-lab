"""Stage 1 - Supervised fine-tuning (SFT).

Teach a small pretrained LM (SmolLM2-135M) to follow a User/Assistant format by
imitating ~100 demonstration pairs. Prints completions before and after training
so the behavior change is visible.

Run:  python3 src/01_sft.py
"""

import argparse

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from utils import BASE_MODEL, DATA, OUTPUTS, get_device, load_jsonl, show_samples, to_chat, use_bf16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=12)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    rows = load_jsonl(DATA / "sft.jsonl")
    dataset = Dataset.from_list(
        [{"text": to_chat(r["prompt"], r["response"], eos=tokenizer.eos_token)} for r in rows]
    )
    print(f"{len(dataset)} SFT examples")

    show_samples(model, tokenizer, "base model (before SFT)")

    config = SFTConfig(
        output_dir=str(OUTPUTS / "sft"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=8,
        learning_rate=args.lr,
        max_length=192,
        bf16=use_bf16(),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer)
    trainer.train()

    trainer.save_model(str(OUTPUTS / "sft"))
    tokenizer.save_pretrained(str(OUTPUTS / "sft"))
    print(f"saved -> {OUTPUTS / 'sft'}")

    # Reload from disk: the trainer's in-memory model still has train-mode
    # wrappers (gradient checkpointing) that break generation.
    model = AutoModelForCausalLM.from_pretrained(str(OUTPUTS / "sft")).to(device)
    show_samples(model, tokenizer, "after SFT")


if __name__ == "__main__":
    main()
