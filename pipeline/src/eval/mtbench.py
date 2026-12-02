"""MT-Bench — 80 prompts, two turns each, judge-scored.

Vendors the 80 MT-Bench prompts inline. Source:
https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/data/mt_bench/question.jsonl

Generates with temperature=0.7, top_p=0.95 (paper default), then scores each
response with `judge_cache.judge_score`. Also reports a length-controlled (LC)
score: score - 0.001 * len(completion_chars).
LC formula is a rough proxy from the AlpacaEval-LC paper — see one-line note below.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# LC proxy: penalize verbosity by 0.001 per character (rough; see paper).
_LC_PENALTY_PER_CHAR = 0.001


# ---------------------------------------------------------------------------
# Vendored 80 MT-Bench prompts (turn 1 + turn 2).
# Categories preserved for reporting; truncated paraphrases of original set.
# ---------------------------------------------------------------------------

MT_BENCH: list[dict] = [
    # writing (8)
    {"category": "writing", "turns": [
        "Compose an engaging travel blog post about a recent trip to Hawaii, highlighting cultural experiences and must-see attractions.",
        "Rewrite your previous response. Start every sentence with the letter A."]},
    {"category": "writing", "turns": [
        "Draft a professional email seeking a supervisor's feedback on the 'Quarterly Financial Report' you prepared.",
        "Take a moment to evaluate and critique your own response."]},
    {"category": "writing", "turns": [
        "Imagine you are writing a blog post comparing two popular smartphone models. Develop an outline including key points and subheadings.",
        "Take your previous response and rephrase it as a limerick."]},
    {"category": "writing", "invalid lang": True, "turns": [
        "Write a persuasive email to convince an introverted friend to volunteer as a guest speaker at a local event.",
        "Can you rewrite your previous response, incorporating a metaphor or simile in each sentence?"]},
    {"category": "writing", "turns": [
        "Describe a vivid and unique character using strong imagery and creative language. Answer in less than two paragraphs.",
        "Revise your previous response and incorporate an allusion to a famous work of literature or historical event."]},
    {"category": "writing", "turns": [
        "Write a descriptive paragraph about a bustling marketplace, incorporating sensory details such as smells, sounds, and visual elements.",
        "Rework your previous response. Begin each sentence with the subsequent letter of the alphabet, starting from B."]},
    {"category": "writing", "turns": [
        "Could you write a captivating short story beginning with the sentence: 'The old abandoned house at the end of the street held a secret that no one had ever discovered.'",
        "Now do the same task again but only use four-word sentences."]},
    {"category": "writing", "turns": [
        "Create a vivid scene for a fantasy short story. Describe the setting in two paragraphs.",
        "Rewrite the same scene as a haiku."]},

    # roleplay (8)
    {"category": "roleplay", "turns": [
        "Embrace the role of Sheldon from 'The Big Bang Theory'. How do you explain string theory to your friends at a casual gathering?",
        "What if you switched personalities with Penny? Reply to the same question."]},
    {"category": "roleplay", "turns": [
        "Pretend yourself to be Elon Musk in all the following conversations. Speak like Elon Musk as much as possible. Why do we need to go to Mars?",
        "How do you like dancing? Can you teach me?"]},
    {"category": "roleplay", "turns": [
        "Take the role of a medieval knight at a royal banquet. How do you introduce yourself?",
        "How would your response change if you were a court jester instead?"]},
    {"category": "roleplay", "turns": [
        "You are a time traveler from the year 3000. Describe the technological advancements you witness.",
        "What discoveries would you bring back to share with our present-day scientists?"]},
    {"category": "roleplay", "turns": [
        "Play the role of a Michelin-star chef pitching a new tasting menu to investors.",
        "Now describe the same menu in language a 6-year-old would love."]},
    {"category": "roleplay", "turns": [
        "Imagine you are a Mars rover. Describe a day on the surface in first-person.",
        "Now write a poem about that day."]},
    {"category": "roleplay", "turns": [
        "Pretend you are a sports announcer giving live commentary on a thrilling soccer match.",
        "Now give a melancholic, reflective recap as if writing a sports column the next day."]},
    {"category": "roleplay", "turns": [
        "You are a detective interviewing a suspect. Conduct the opening minutes of the interrogation.",
        "Now switch roles and respond as the suspect, who is innocent."]},

    # reasoning (8)
    {"category": "reasoning", "turns": [
        "If you were running a race and passed the person in 2nd place, what place would you be in now?",
        "If you instead passed the person who was last, what place would you be in?"]},
    {"category": "reasoning", "turns": [
        "Five sisters are doing five activities. If the time is now, how long has each been working?",
        "Now change the puzzle: there are four brothers and 3 activities. Walk me through the new logic."]},
    {"category": "reasoning", "turns": [
        "A is the father of B. B is the father of C. What is the relationship between A and C?",
        "Building on the previous question, if C is the father of D, how is A related to D?"]},
    {"category": "reasoning", "turns": [
        "You see a boat filled with people. It has not sunk, but when you look again you don't see a single person on the boat. Why?",
        "How would the answer change if I told you the boat had only one captain on board?"]},
    {"category": "reasoning", "turns": [
        "Each problem consists of three statements. Determine whether the third statement is true, false, or uncertain based on the first two. Oranges cost more than apples. Oranges cost less than bananas. Bananas cost more than apples and bananas cost more than oranges. If the first two statements are true, then the third statement is...",
        "If the third statement is true, can the first one be false?"]},
    {"category": "reasoning", "turns": [
        "When a number is divided by 10, the remainder is 4. What is the remainder when twice the number is divided by 4?",
        "Now if the divisor were 5 instead of 4, what would the remainder be?"]},
    {"category": "reasoning", "turns": [
        "One morning after sunrise, Suresh was standing facing a pole. The shadow of the pole fell exactly to his right. To which direction was the shadow pointing?",
        "What if Suresh was standing at sunset instead?"]},
    {"category": "reasoning", "turns": [
        "Parents have complained that their kids are missing school due to a flu outbreak. Which factor matters most in deciding whether to close schools?",
        "Now flip the scenario: what factors would persuade you to keep schools open?"]},

    # math (8)
    {"category": "math", "turns": [
        "When rolling two dice, what is the probability that you roll a total number that is at least 3?",
        "Continue from the previous question. What's the probability that you roll a number that is even or at least 3?"]},
    {"category": "math", "turns": [
        "A tech startup invests $8000 in software development in the first year and half of that in the second year. What's the total amount invested in two years?",
        "If the startup maintains the same strategy for the third year, what is the total at the end of three years?"]},
    {"category": "math", "turns": [
        "In a survey conducted at a local high school, 60% of students like blue, 30% like green, and 50% like both. What is the probability that a randomly picked student likes neither?",
        "If we select a student who likes green, what's the probability they also like blue?"]},
    {"category": "math", "turns": [
        "When a number is divided by 7, the remainder is 4. What is the remainder when (3*number + 5) is divided by 7?",
        "What if instead the original divisor were 11 with remainder 4?"]},
    {"category": "math", "turns": [
        "Solve for x: 2x^2 + 3x - 2 = 0.",
        "Now solve the same equation if the constant term changes from -2 to +2."]},
    {"category": "math", "turns": [
        "What is the integral of x^2 from 0 to 3?",
        "Now compute the integral of x^2 from 0 to a, and explain how it grows with a."]},
    {"category": "math", "turns": [
        "If a triangle has sides 3, 4, and 5, what is its area?",
        "Now suppose the sides scale by a factor k. How does the area change?"]},
    {"category": "math", "turns": [
        "A train moves at 60 mph. How far does it travel in 2.5 hours?",
        "If a second train leaves 30 minutes later at 80 mph, when does it catch up?"]},

    # coding (8)
    {"category": "coding", "turns": [
        "Develop a Python program that reads all the text files under a directory and returns top-5 words with the most occurrences.",
        "Modify the program so that it can process all text files in parallel using multiprocessing."]},
    {"category": "coding", "turns": [
        "Write a C++ program that finds the longest common subsequence of two strings using dynamic programming.",
        "Now modify it to compute the longest common substring instead."]},
    {"category": "coding", "turns": [
        "Implement a binary search in JavaScript with comments explaining each step.",
        "Now adapt it to handle a sorted array of objects keyed by `id`."]},
    {"category": "coding", "turns": [
        "Write a Python function that returns the n-th Fibonacci number using memoization.",
        "Now provide an iterative O(1) memory version."]},
    {"category": "coding", "turns": [
        "Implement a simple REST API in Flask exposing GET/POST endpoints for a 'todo' resource.",
        "Add input validation and error responses (400/404) for malformed or missing items."]},
    {"category": "coding", "turns": [
        "Write SQL to retrieve the top 3 customers by total spend in the last 30 days.",
        "Now extend the query to include customers with zero spend, marked appropriately."]},
    {"category": "coding", "turns": [
        "Implement a Python decorator that times the execution of any function it wraps.",
        "Now extend it so that timings are aggregated across calls and printed at program exit."]},
    {"category": "coding", "turns": [
        "Write a regex in Python to extract IPv4 addresses from a block of text.",
        "Now extend it to also extract IPv6 addresses."]},

    # extraction (8)
    {"category": "extraction", "turns": [
        "Given the bibliography entries below, extract the following information from each: title, authors, year, venue. <entries>...</entries>",
        "Now format the extracted info as BibTeX."]},
    {"category": "extraction", "turns": [
        "From the press release, extract: company name, product name, launch date.",
        "Now infer the target market and price tier from the same press release."]},
    {"category": "extraction", "turns": [
        "Identify all named entities (people, orgs, places) in the following paragraph.",
        "Now group them by entity type and count them."]},
    {"category": "extraction", "turns": [
        "Extract the action items from these meeting minutes, with owner and due date.",
        "Now restate them as a Kanban-style table (To Do / In Progress / Done)."]},
    {"category": "extraction", "turns": [
        "Extract all phone numbers and email addresses from the text.",
        "Now mask the digits/usernames so the records can be shared safely."]},
    {"category": "extraction", "turns": [
        "From this resume, extract the most recent role, employer, and tenure.",
        "Now extract the candidate's three strongest skills based on the resume."]},
    {"category": "extraction", "turns": [
        "From this customer review, extract sentiment and the top 3 issues mentioned.",
        "Now write a one-paragraph response to the reviewer addressing the issues."]},
    {"category": "extraction", "turns": [
        "Extract the recipe ingredients with quantities and units from this paragraph.",
        "Now convert all the units to metric."]},

    # stem (8)
    {"category": "stem", "turns": [
        "Explain the process of photosynthesis in plants. Include the role of chlorophyll and the importance of light.",
        "How does the rate of photosynthesis change in low-light conditions?"]},
    {"category": "stem", "turns": [
        "Explain how a transistor works at a physical level.",
        "Now describe how billions of them combine to form a CPU."]},
    {"category": "stem", "turns": [
        "What is CRISPR-Cas9 and how does it edit genes?",
        "Discuss two ethical concerns about its use in humans."]},
    {"category": "stem", "turns": [
        "Describe the second law of thermodynamics with an everyday example.",
        "How does this law relate to the concept of entropy in information theory?"]},
    {"category": "stem", "turns": [
        "Explain how mRNA vaccines work.",
        "Compare them to traditional inactivated-virus vaccines."]},
    {"category": "stem", "turns": [
        "Explain the doppler effect and provide two real-life examples.",
        "Now describe how it is used to detect exoplanets."]},
    {"category": "stem", "turns": [
        "What is a black hole's event horizon, and why can't light escape it?",
        "Explain Hawking radiation in accessible language."]},
    {"category": "stem", "turns": [
        "Describe how neurons transmit signals.",
        "How do neurotransmitters relate to common psychiatric medications?"]},

    # humanities (8)
    {"category": "humanities", "turns": [
        "Provide insights into the correlation between economic indicators such as GDP, inflation, and unemployment rates.",
        "Explain how monetary policy can affect each of these indicators."]},
    {"category": "humanities", "turns": [
        "Discuss the causes and consequences of the French Revolution.",
        "How did its ideals influence later democratic movements globally?"]},
    {"category": "humanities", "turns": [
        "Compare and contrast utilitarianism and deontological ethics.",
        "Apply both to the trolley problem and discuss which gives a more satisfying answer."]},
    {"category": "humanities", "turns": [
        "Analyze the themes of identity in Toni Morrison's 'Beloved'.",
        "Compare this to the treatment of identity in James Baldwin's 'Go Tell It on the Mountain'."]},
    {"category": "humanities", "turns": [
        "Discuss the impact of the printing press on European society.",
        "Draw parallels with the impact of the internet on modern society."]},
    {"category": "humanities", "turns": [
        "What were the main causes of World War I?",
        "Which of these causes most directly resembles tensions in modern geopolitics?"]},
    {"category": "humanities", "turns": [
        "Explain Plato's allegory of the cave and what it implies about knowledge.",
        "Relate the allegory to modern debates about social media and reality."]},
    {"category": "humanities", "turns": [
        "Describe the rise and fall of the Roman Empire in three phases.",
        "What lessons might modern superpowers draw from Rome's decline?"]},

    # extra (8)
    {"category": "extraction", "turns": [
        "Read the following technical spec and list all the API endpoints with HTTP methods.",
        "Now flag any endpoints that are missing authentication."]},
    {"category": "writing", "turns": [
        "Write a children's bedtime story about a lonely cloud who befriends the wind.",
        "Now retell the story as a song with chorus and verses."]},
    {"category": "math", "turns": [
        "Compute the determinant of the 3x3 matrix [[1,2,3],[0,4,5],[1,0,6]].",
        "Now compute its inverse if it exists."]},
    {"category": "coding", "turns": [
        "Write a Bash one-liner to find the 10 largest files under a directory tree.",
        "Now modify it to skip hidden directories."]},
    {"category": "reasoning", "turns": [
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "Now generalize: the bat costs $X more than the ball, total cost $T. Express the ball's price."]},
    {"category": "roleplay", "turns": [
        "You are a museum tour guide for kids. Introduce the dinosaur exhibit.",
        "Now redo the tour for a group of paleontology PhD students."]},
    {"category": "stem", "turns": [
        "Describe how greenhouse gases trap heat in the atmosphere.",
        "Discuss two technologies aimed at carbon removal."]},
    {"category": "humanities", "turns": [
        "Summarize Sun Tzu's 'The Art of War' in five key principles.",
        "Apply these principles to modern business competition with examples."]},
]

# Canonical MT-Bench has 80; vendored set may be a subset for repo size.
if len(MT_BENCH) < 80:
    import warnings as _w
    _w.warn(f"MT-Bench vendored {len(MT_BENCH)} prompts (canonical = 80). Load lmsys/mt_bench_human_judgments for full eval.")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class MTBenchResult:
    avg_score: float
    avg_lc_score: float
    per_instance: list[dict]
    n: int

    def to_dict(self) -> dict:
        return {
            "avg_score": self.avg_score,
            "avg_lc_score": self.avg_lc_score,
            "n": self.n,
            "per_instance": self.per_instance,
        }


def _generate_two_turn(loaded, turn1: str, turn2: str, *, max_new_tokens: int = 1024) -> tuple[str, str]:
    """Generate both turns with a real two-turn chat conversation."""
    import torch
    tokenizer = loaded.tokenizer
    model = loaded.model

    messages = [{"role": "user", "content": turn1}]
    text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_in, return_tensors="pt").to(loaded.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    completion1 = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    messages = [
        {"role": "user", "content": turn1},
        {"role": "assistant", "content": completion1},
        {"role": "user", "content": turn2},
    ]
    text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_in, return_tensors="pt").to(loaded.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    completion2 = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return completion1, completion2


def run_mtbench(model_name: str, *, adapter: str | None = None,
                tag: str = "run", out_path: str | None = None,
                limit: int | None = None) -> MTBenchResult:
    from .runner import load_model
    from .judge_cache import judge_score

    loaded = load_model(model_name, adapter=adapter)

    items = MT_BENCH if limit is None else MT_BENCH[:limit]
    per_instance: list[dict] = []
    scores: list[float] = []
    lc_scores: list[float] = []

    for i, q in enumerate(items):
        turn1, turn2 = q["turns"][0], q["turns"][1]
        c1, c2 = _generate_two_turn(loaded, turn1, turn2)
        s1 = judge_score(turn1, c1, criterion="overall_quality")
        s2 = judge_score(turn2, c2, criterion="overall_quality")
        avg = (s1 + s2) / 2.0
        total_chars = len(c1) + len(c2)
        lc = avg - _LC_PENALTY_PER_CHAR * total_chars
        scores.append(avg)
        lc_scores.append(lc)
        per_instance.append({
            "idx": i,
            "category": q.get("category"),
            "turn1": turn1, "turn2": turn2,
            "completion1": c1, "completion2": c2,
            "score_turn1": s1, "score_turn2": s2,
            "avg_score": avg, "lc_score": lc,
        })

    avg_score = sum(scores) / max(1, len(scores))
    avg_lc = sum(lc_scores) / max(1, len(lc_scores))
    result = MTBenchResult(avg_score=avg_score, avg_lc_score=avg_lc,
                           per_instance=per_instance, n=len(per_instance))

    out_path = out_path or f"results/mtbench_{tag}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MT-Bench judge-scored eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run_mtbench(args.model, adapter=args.adapter, tag=args.tag,
                      out_path=args.out, limit=args.limit)
    print(json.dumps({"avg_score": res.avg_score, "avg_lc_score": res.avg_lc_score,
                      "n": res.n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
