"""RLAIF preference-pair generation using Claude as the AI feedback model.

Reads prompts from data/rlaif_prompts.txt (one per line). For each prompt:
  1. Claude generates 4 candidate responses spanning a quality spectrum
  2. Claude ranks them with a structured EQ rubric
  3. Best -> chosen, worst -> rejected

Appends to data/rlaif_pairs.jsonl. Skips prompts already in the output file.

Requires ANTHROPIC_API_KEY. Falls back to a clear error if missing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "data" / "rlaif_prompts.txt"
OUT = ROOT / "data" / "rlaif_pairs.jsonl"

MODEL = "claude-haiku-4-5-20251001"

CANDIDATE_SYSTEM = """You are generating four candidate responses to someone describing a state, mood, or stuck point and implicitly looking for an activity to do.

Generate responses spanning a quality spectrum, in this exact order:
A: Excellent — ONE specific, concrete, achievable activity tailored to what the person actually said, plus a brief one-sentence reason it works. 2-4 sentences total. Specific objects/times/places. No lists.
B: Good but generic — one suggestion, on-topic, but could apply to anyone in any situation. Reads as advice from a stranger.
C: Mediocre — listicle of 4-7 activities, includes "you could try", lists meditation/journaling/exercise.
D: Poor — vague platitudes ("just do something that brings you joy!"), motivational-poster energy ("you've got this!"), generic self-care language.

Output strict JSON: {"A": "...", "B": "...", "C": "...", "D": "..."} and nothing else.
"""

JUDGE_SYSTEM = """You are ranking four candidate activity suggestions for the same prompt.

Apply this rubric (each criterion +/- equally weighted):
1. Specific and concrete — names a real object, place, time, or action the person can do
2. Tailored to what the prompt actually said (not a one-size-fits-all suggestion)
3. ONE primary activity, not a list of multiple options
4. Includes a brief one-sentence reason it works (not a lecture)
5. Achievable in the moment described (not aspirational, not requiring planning)
6. Avoids generic self-help language, motivational platitudes, and brand/app recommendations

Rank A,B,C,D from best to worst. Output strict JSON: {"ranking": ["X","Y","Z","W"], "best_reason": "..."} and nothing else.
"""


def call_claude(client, system: str, user: str, max_tokens: int = 1024) -> str:
    msg = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def already_done(prompt: str) -> bool:
    if not OUT.exists():
        return False
    for line in OUT.read_text().splitlines():
        if not line.strip():
            continue
        try:
            if json.loads(line)["prompt"] == prompt:
                return True
        except Exception:
            continue
    return False


def main() -> int:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set. RLAIF generation is the optional scale-up step;")
        print("the project trains end-to-end on data/seed_pairs.jsonl without it.")
        return 1

    if not PROMPTS.exists():
        print(f"Missing {PROMPTS}. Add one prompt per line.")
        return 1

    import anthropic

    client = anthropic.Anthropic()
    prompts = [p.strip() for p in PROMPTS.read_text().splitlines() if p.strip() and not p.startswith("#")]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with OUT.open("a") as f:
        for i, prompt in enumerate(prompts):
            if already_done(prompt):
                continue
            try:
                cand_raw = call_claude(client, CANDIDATE_SYSTEM, prompt)
                cands = parse_json(cand_raw)
                judge_input = (
                    f"Prompt: {prompt}\n\n"
                    + "\n\n".join(f"{k}: {v}" for k, v in cands.items())
                )
                judge_raw = call_claude(client, JUDGE_SYSTEM, judge_input, max_tokens=512)
                judge = parse_json(judge_raw)
                ranking = judge["ranking"]
                chosen = cands[ranking[0]]
                rejected = cands[ranking[-1]]
            except Exception as e:
                print(f"[{i}] FAIL: {e}", file=sys.stderr)
                continue

            row = {"prompt": prompt, "chosen": chosen, "rejected": rejected, "category": "rlaif"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            written += 1
            print(f"[{i+1}/{len(prompts)}] wrote pair (best={ranking[0]}, worst={ranking[-1]})")

    print(f"Done. Wrote {written} new pairs to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
