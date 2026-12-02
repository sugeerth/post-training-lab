"""Deterministically generate the three tiny datasets used by the pipeline.

Run:  python3 data/generate_data.py

Produces (in the same directory as this script):
  sft.jsonl          - instruction/response pairs for supervised fine-tuning
  preferences.jsonl  - prompt/chosen/rejected triples for the reward model and DPO
  rft_math.jsonl     - prompts with verifiable numeric answers for GRPO (RFT)
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = random.Random(0)

GLOSSARY = {
    "gradient descent": "Gradient descent is an optimization method that repeatedly nudges model parameters in the direction that most reduces the loss.",
    "overfitting": "Overfitting is when a model memorizes its training data and performs poorly on new, unseen data.",
    "a tokenizer": "A tokenizer splits text into tokens, the small units (words or word pieces) that a language model actually reads.",
    "a learning rate": "The learning rate controls how large a step the optimizer takes on each update; too high diverges, too low is slow.",
    "supervised fine-tuning": "Supervised fine-tuning (SFT) trains a pretrained model on example prompt-response pairs so it imitates the demonstrated behavior.",
    "RLHF": "RLHF (reinforcement learning from human feedback) optimizes a model against a reward model trained on human preference comparisons.",
    "a reward model": "A reward model scores how good a response is; it is trained on pairs of responses where humans picked the better one.",
    "DPO": "DPO (direct preference optimization) fine-tunes directly on preference pairs, raising the likelihood of chosen answers over rejected ones without a separate reward model.",
    "RFT": "RFT (reinforcement fine-tuning) rewards a model for outputs that pass a programmatic check, such as a math answer being correct.",
    "a loss function": "A loss function measures how far the model's prediction is from the target; training minimizes it.",
    "backpropagation": "Backpropagation computes the gradient of the loss with respect to every parameter by applying the chain rule backwards through the network.",
    "an epoch": "An epoch is one full pass of the training process over the entire training dataset.",
    "a transformer": "A transformer is a neural network architecture built on attention, which lets every token directly look at every other token.",
    "attention": "Attention lets a model weigh which earlier tokens matter most when predicting the next one.",
    "a KL penalty": "A KL penalty keeps the fine-tuned policy close to a reference model, preventing reward hacking and preserving fluency.",
    "temperature": "Temperature scales the randomness of sampling; low temperature picks likely tokens, high temperature explores unlikely ones.",
    "perplexity": "Perplexity measures how surprised a model is by text; lower perplexity means better next-token prediction.",
    "a policy model": "In RLHF, the policy model is the language model being optimized to produce high-reward responses.",
    "batch size": "Batch size is the number of training examples used to compute one gradient update.",
    "regularization": "Regularization is any technique that discourages overfitting, such as weight decay or dropout.",
    "dropout": "Dropout randomly zeroes activations during training so the network cannot rely on any single unit.",
    "GRPO": "GRPO (group relative policy optimization) samples several completions per prompt and reinforces the ones scoring above the group average.",
    "a checkpoint": "A checkpoint is a saved snapshot of model weights that training can resume from or evaluation can load.",
    "zero-shot learning": "Zero-shot learning is when a model performs a task from instructions alone, with no task-specific training examples.",
}

LISTS = {
    "Name three fruits.": "Apples, bananas, and cherries.",
    "Name three primary colors.": "Red, blue, and yellow.",
    "Name three planets.": "Mercury, Venus, and Mars.",
    "Name three programming languages.": "Python, JavaScript, and Rust.",
    "Name three oceans.": "The Pacific, the Atlantic, and the Indian Ocean.",
    "Name three mammals.": "Dogs, elephants, and whales.",
    "Name three musical instruments.": "The piano, the guitar, and the violin.",
    "Name three units of time.": "Seconds, minutes, and hours.",
    "Name three parts of a neural network.": "Weights, biases, and activation functions.",
    "Name three common optimizers.": "SGD, Adam, and AdamW.",
}

RAMBLE = (
    "Well, that is honestly a really big question and there are many schools of "
    "thought on this topic, and it kind of depends on the context and who you ask, "
    "but broadly speaking, without going into too much detail, "
)
RUDE = "I don't know, look it up yourself."


def sft_examples():
    rows = []
    for term, definition in GLOSSARY.items():
        rows.append({"prompt": f"What is {term}?", "response": definition})
    for q, a in LISTS.items():
        rows.append({"prompt": q, "response": a})
    for _ in range(40):
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        if rng.random() < 0.5:
            rows.append({"prompt": f"What is {a} + {b}?", "response": f"{a} + {b} = {a + b}."})
        else:
            hi, lo = max(a, b), min(a, b)
            rows.append({"prompt": f"What is {hi} - {lo}?", "response": f"{hi} - {lo} = {hi - lo}."})
    return rows


def preference_examples(sft_rows):
    rows = []
    for row in rng.sample(sft_rows, 60):
        style = rng.random()
        if style < 0.4 and "=" in row["response"]:
            correct = int(row["response"].rstrip(".").split("=")[-1])
            wrong = correct + rng.choice([-2, -1, 1, 2])
            rejected = row["response"].replace(f"= {correct}", f"= {wrong}")
        elif style < 0.7:
            rejected = RAMBLE + row["response"][0].lower() + row["response"][1:]
        else:
            rejected = RUDE
        rows.append({"prompt": row["prompt"], "chosen": row["response"], "rejected": rejected})
    return rows


def rft_examples():
    """Mix easy single-digit problems (the SFT data covered these) with harder
    two-digit ones (it didn't), so the policy starts mid-accuracy and GRPO has
    real headroom to improve."""
    rows = []
    for i in range(64):
        if i % 2 == 0:
            a, b = rng.randint(2, 9), rng.randint(2, 9)
        else:
            a, b = rng.randint(12, 58), rng.randint(3, 39)
        if rng.random() < 0.5:
            q, ans = f"{a} + {b}", a + b
        else:
            hi, lo = max(a, b), min(a, b)
            q, ans = f"{hi} - {lo}", hi - lo
        rows.append({"prompt": f"What is {q}? Reply with only the number.", "answer": str(ans)})
    rng.shuffle(rows)
    return rows


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows):3d} rows -> {path}")


if __name__ == "__main__":
    sft = sft_examples()
    write_jsonl(HERE / "sft.jsonl", sft)
    write_jsonl(HERE / "preferences.jsonl", preference_examples(sft))
    write_jsonl(HERE / "rft_math.jsonl", rft_examples())
