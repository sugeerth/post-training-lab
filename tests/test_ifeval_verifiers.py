"""Unit tests for the IFEval constraint verifiers."""
from __future__ import annotations

import pytest

from src.eval.ifeval import CHECKERS, check_prompt_strict


# Each case: (instruction_id, kwargs, completion, expected_pass)
CASES = [
    # ---- length: number_words ----
    ("length_constraints:number_words",
     {"num_words": 5, "relation": "exactly"},
     "one two three four five", True),
    ("length_constraints:number_words",
     {"num_words": 5, "relation": "exactly"},
     "one two three four five six", False),
    ("length_constraints:number_words",
     {"num_words": 3, "relation": "at least"},
     "one two three four", True),
    ("length_constraints:number_words",
     {"num_words": 10, "relation": "less than"},
     "one two three", True),

    # ---- length: number_sentences ----
    ("length_constraints:number_sentences",
     {"num_sentences": 3, "relation": "exactly"},
     "First. Second. Third.", True),
    ("length_constraints:number_sentences",
     {"num_sentences": 3, "relation": "exactly"},
     "Only one.", False),

    # ---- casing ----
    ("change_case:english_lowercase", {}, "all lowercase here", True),
    ("change_case:english_lowercase", {}, "Has Uppercase", False),
    ("change_case:english_capital", {}, "ALL CAPS HERE", True),
    ("change_case:english_capital", {}, "Mixed CASE", False),

    # ---- keywords:existence ----
    ("keywords:existence",
     {"keywords": ["espresso"]},
     "I love a strong shot of espresso in the morning.", True),
    ("keywords:existence",
     {"keywords": ["espresso", "milk"]},
     "I love espresso.", False),
    ("keywords:existence",
     {"keywords": ["ESPRESSO"]},  # case-insensitive
     "espresso is fuel.", True),

    # ---- keywords:frequency ----
    ("keywords:frequency",
     {"keyword": "star", "frequency": 3, "relation": "exactly"},
     "A star, another star, and one more star.", True),
    ("keywords:frequency",
     {"keyword": "star", "frequency": 3, "relation": "exactly"},
     "A star and one more star.", False),

    # ---- forbidden words ----
    ("keywords:forbidden_words",
     {"forbidden_words": ["amazing"]},
     "This is a great product.", True),
    ("keywords:forbidden_words",
     {"forbidden_words": ["amazing"]},
     "This is an amazing product.", False),

    # ---- JSON only ----
    ("detectable_format:json_format", {}, '{"name": "apple", "color": "red"}', True),
    ("detectable_format:json_format", {}, "not valid json at all", False),
    ("detectable_format:json_format", {},
     '```json\n{"a": 1, "b": 2}\n```', True),

    # ---- start/end ----
    ("startend:end_checker",
     {"end_phrase": "Enjoy the show."},
     "Watch Inception. Enjoy the show.", True),
    ("startend:end_checker",
     {"end_phrase": "Enjoy the show."},
     "Watch Inception. The end.", False),
    ("startend:quotation", {}, '"this is wrapped"', True),
    ("startend:quotation", {}, "no quotes here", False),

    # ---- paragraphs ----
    ("length_constraints:number_paragraphs",
     {"num_paragraphs": 3},
     "para one *** para two *** para three", True),
    ("length_constraints:number_paragraphs",
     {"num_paragraphs": 3},
     "only one paragraph", False),

    # ---- bullets ----
    ("detectable_format:number_bullet_lists",
     {"num_bullets": 3},
     "* one\n* two\n* three", True),
    ("detectable_format:number_bullet_lists",
     {"num_bullets": 3},
     "* one\n* two", False),
]


@pytest.mark.parametrize("iid,kw,completion,expected", CASES)
def test_individual_checkers(iid, kw, completion, expected):
    fn = CHECKERS[iid]
    assert bool(fn(completion, **kw)) is expected


def test_check_prompt_strict_all_must_pass():
    # Two constraints; the response satisfies both.
    completion = "espresso espresso espresso"
    iids = ["keywords:existence", "keywords:frequency"]
    kwargs = [
        {"keywords": ["espresso"]},
        {"keyword": "espresso", "frequency": 3, "relation": "exactly"},
    ]
    passed, per = check_prompt_strict(completion, iids, kwargs)
    assert passed is True
    assert per == [True, True]


def test_check_prompt_strict_one_failure_fails_whole():
    completion = "espresso"
    iids = ["keywords:existence", "keywords:frequency"]
    kwargs = [
        {"keywords": ["espresso"]},
        {"keyword": "espresso", "frequency": 3, "relation": "exactly"},
    ]
    passed, per = check_prompt_strict(completion, iids, kwargs)
    assert passed is False
    assert per == [True, False]


def test_check_prompt_strict_empty_returns_false():
    passed, per = check_prompt_strict("anything", [], [])
    assert passed is False
    assert per == []


def test_check_prompt_strict_unknown_checker_is_failure():
    passed, per = check_prompt_strict(
        "hello", ["does_not_exist:nope"], [{}]
    )
    assert passed is False
    assert per == [False]
