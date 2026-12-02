"""Three evals against the held-out 18 pairs:
  1. Reward-model accuracy: does DPO model assign higher logprob to chosen than rejected?
  2. Win-rate vs base, judged by Claude Haiku (stub if no ANTHROPIC_API_KEY).
  3. Five qualitative side-by-side completions (saved to results/qualitative.md).

Outputs results/eval.json (machine-readable) and results/qualitative.md (human-readable).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_utils import SYSTEM_PROMPT, load_pairs

ROOT = Path(__file__).resolve().parents[1]
EVAL_JSONL = ROOT / "data" / "eval.jsonl"
DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = ROOT / "checkpoints" / "qwen-eq-dpo" / "final"
RESULTS_JSON = ROOT / "results" / "eval.json"
QUAL_MD = ROOT / "results" / "qualitative.md"

JUDGE_MODEL = "claude-haiku-4-5-20251001"
JUDGE_SYSTEM = """Two assistants (A and B) responded to someone sharing emotional difficulty.
Pick the better response using this rubric:
1. Validates the specific feeling without minimizing
2. Reflects the underlying tension (shows real understanding, not parroting)
3. Asks ONE open question OR offers ONE concrete reframe — does not list advice / resources / apps
4. Avoids clinical language, toxic positivity, "you should"
5. Concise and emotionally efficient

Output strict JSON: {"winner": "A" | "B" | "tie", "reason": "<one sentence>"} and nothing else.
"""


def detect_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


def build_chat(tokenizer, user: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.no_grad()
def response_logprob(
    model, tokenizer, prompt_text: str, response_text: str, device: str
) -> tuple[float, int]:
    """Sum logprob of response tokens conditioned on prompt. Returns (logprob, n_tokens)."""
    full = prompt_text + response_text
    enc_full = tokenizer(full, return_tensors="pt").to(device)
    enc_prompt = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = enc_prompt.input_ids.shape[1]

    logits = model(**enc_full).logits[0]
    targets = enc_full.input_ids[0, 1:]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    response_lp = tok_lp[prompt_len - 1 :].sum().item()
    n_response_tokens = tok_lp[prompt_len - 1 :].shape[0]
    return response_lp, n_response_tokens


def reward_accuracy(dpo_model, base_model, tokenizer, eval_rows, device: str) -> dict:
    """DPO implicit reward = log π_dpo(y|x) - log π_base(y|x).

    Reward accuracy = fraction of pairs where reward(chosen) > reward(rejected).
    This is what TRL's `rewards/accuracies` metric reports during training.
    Robust to the length asymmetry between chosen and rejected.

    Also reports length-normalized logprob accuracy as a secondary signal.
    """
    correct_implicit, correct_normed, total, implicit_margins, normed_margins = 0, 0, 0, [], []
    for row in eval_rows:
        user = row["prompt"][1]["content"]
        chosen = row["chosen"][0]["content"]
        rejected = row["rejected"][0]["content"]
        prompt_text = build_chat(tokenizer, user)

        lp_dpo_c, n_c = response_logprob(dpo_model, tokenizer, prompt_text, chosen, device)
        lp_dpo_r, n_r = response_logprob(dpo_model, tokenizer, prompt_text, rejected, device)
        lp_base_c, _ = response_logprob(base_model, tokenizer, prompt_text, chosen, device)
        lp_base_r, _ = response_logprob(base_model, tokenizer, prompt_text, rejected, device)

        # DPO implicit reward (β factored out — only sign matters for accuracy)
        r_c = lp_dpo_c - lp_base_c
        r_r = lp_dpo_r - lp_base_r
        if r_c > r_r:
            correct_implicit += 1
        implicit_margins.append(r_c - r_r)

        # Length-normalized logprob (per-token avg, SimPO-style)
        norm_c = lp_dpo_c / n_c
        norm_r = lp_dpo_r / n_r
        if norm_c > norm_r:
            correct_normed += 1
        normed_margins.append(norm_c - norm_r)

        total += 1

    return {
        "implicit_reward_accuracy": correct_implicit / total,
        "implicit_reward_mean_margin": sum(implicit_margins) / len(implicit_margins),
        "length_normalized_logprob_accuracy": correct_normed / total,
        "length_normalized_mean_margin": sum(normed_margins) / len(normed_margins),
        "n": total,
    }


@torch.no_grad()
def generate(model, tokenizer, user: str, device: str, max_new_tokens: int = 200) -> str:
    prompt = build_chat(tokenizer, user)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        repetition_penalty=1.05,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
    return text.strip()


def llm_judge(client, prompt: str, resp_a: str, resp_b: str) -> dict:
    user = f"Prompt from the person:\n{prompt}\n\nResponse A:\n{resp_a}\n\nResponse B:\n{resp_b}"
    msg = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=200,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    text = msg.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def winrate_vs_base(base_model, dpo_model, tokenizer, eval_rows, device: str) -> dict:
    """If ANTHROPIC_API_KEY: judge each pair with Claude. Otherwise return stub."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    completions = []
    for i, row in enumerate(eval_rows):
        user = row["prompt"][1]["content"]
        base_resp = generate(base_model, tokenizer, user, device)
        dpo_resp = generate(dpo_model, tokenizer, user, device)
        completions.append({"prompt": user, "base": base_resp, "dpo": dpo_resp})
        print(f"  [{i + 1}/{len(eval_rows)}] generated")

    if not api_key:
        return {
            "judged": False,
            "reason": "ANTHROPIC_API_KEY not set — completions saved, judging skipped.",
            "n": len(eval_rows),
            "completions": completions,
        }

    import random

    import anthropic

    client = anthropic.Anthropic()
    rng = random.Random(13)
    wins = ties = losses = 0
    judgements = []
    for i, c in enumerate(completions):
        # Randomize A/B ordering to avoid positional bias
        dpo_is_a = rng.random() < 0.5
        a, b = (c["dpo"], c["base"]) if dpo_is_a else (c["base"], c["dpo"])
        try:
            verdict = llm_judge(client, c["prompt"], a, b)
        except Exception as e:
            print(f"  [{i + 1}] judge failed: {e}")
            continue
        winner = verdict.get("winner", "tie").upper()
        if winner == "TIE":
            ties += 1
            outcome = "tie"
        elif (winner == "A" and dpo_is_a) or (winner == "B" and not dpo_is_a):
            wins += 1
            outcome = "dpo_win"
        else:
            losses += 1
            outcome = "base_win"
        judgements.append({**c, "outcome": outcome, "reason": verdict.get("reason", "")})
        print(f"  [{i + 1}/{len(completions)}] {outcome}")

    n = wins + losses + ties
    return {
        "judged": True,
        "n": n,
        "dpo_wins": wins,
        "ties": ties,
        "base_wins": losses,
        "win_rate_excl_ties": wins / max(1, wins + losses),
        "win_rate_incl_ties": (wins + 0.5 * ties) / max(1, n),
        "judgements": judgements,
    }


def write_qualitative(completions: list[dict], k: int = 5) -> None:
    QUAL_MD.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Qualitative side-by-side: base vs DPO\n"]
    for i, c in enumerate(completions[:k], 1):
        lines += [
            f"## Example {i}",
            "",
            f"**Prompt:** {c['prompt']}",
            "",
            "**Base:**",
            "",
            f"> {c['base']}",
            "",
            "**DPO:**",
            "",
            f"> {c['dpo']}",
            "",
            "---",
            "",
        ]
    QUAL_MD.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--limit", type=int, default=None, help="Eval on first N pairs only")
    args = parser.parse_args()

    device, dtype = detect_device()
    print(f"[device] {device}  dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[load] base model")
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, attn_implementation="eager").to(
        device
    )
    base.eval()

    print("[load] dpo adapter")
    dpo_base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=dtype, attn_implementation="eager"
    ).to(device)
    dpo = PeftModel.from_pretrained(dpo_base, args.adapter).to(device)
    dpo.eval()

    eval_rows = list(load_pairs(EVAL_JSONL))
    if args.limit:
        eval_rows = eval_rows[: args.limit]
    print(f"[data] eval pairs: {len(eval_rows)}")

    print("[1/2] reward accuracy (DPO implicit reward + length-normalized logprob)")
    reward = reward_accuracy(dpo, base, tokenizer, eval_rows, device)
    print(
        f"      implicit_reward_acc={reward['implicit_reward_accuracy']:.3f}  margin={reward['implicit_reward_mean_margin']:+.3f}"
    )
    print(
        f"      length_norm_logprob_acc={reward['length_normalized_logprob_accuracy']:.3f}  margin={reward['length_normalized_mean_margin']:+.4f}"
    )

    print("[2/2] generating base vs DPO completions for win-rate")
    winrate = winrate_vs_base(base, dpo, tokenizer, eval_rows, device)

    completions = winrate.get("judgements") or winrate.get("completions") or []
    write_qualitative(completions)

    out = {
        "model": {"base": args.base, "adapter": args.adapter},
        "n_eval": len(eval_rows),
        "reward_accuracy": reward,
        "win_rate": {k: v for k, v in winrate.items() if k not in ("completions", "judgements")},
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out, indent=2))
    print(f"[saved] {RESULTS_JSON}")
    print(f"[saved] {QUAL_MD}")


if __name__ == "__main__":
    main()
