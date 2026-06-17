"""Tests for src.data.contamination.ngram_overlap."""
from __future__ import annotations

from src.data.contamination import ngram_overlap


def test_ngram_overlap_surfaces_known_8gram():
    # Both texts share an explicit 12-word run; the 8-grams should be a
    # near-100% subset of train_ngrams.
    shared = "the quick brown fox jumps over the lazy dog with grace today"
    train = [
        "this is some unrelated training text that talks about cooking",
        shared + " and other random unrelated content goes here too",
    ]
    eval_texts = [
        shared,                                 # heavy overlap expected
        "a completely unrelated evaluation prompt about astronomy and stars",
    ]
    rows = ngram_overlap(train, eval_texts, n=8, threshold=0.4)
    assert len(rows) == 1
    hit = rows[0]
    assert hit["eval_idx"] == 0
    assert hit["frac_overlap"] >= 0.4
    assert hit["n_hits"] > 0


def test_ngram_overlap_no_matches_returns_empty():
    train = ["alpha beta gamma delta epsilon zeta eta theta iota kappa"]
    eval_texts = ["one two three four five six seven eight nine ten"]
    rows = ngram_overlap(train, eval_texts, n=8, threshold=0.4)
    assert rows == []


def test_ngram_overlap_below_threshold_is_filtered():
    # Eval shares only a tiny portion (~1 8-gram out of many) with train -> below 0.4.
    long_eval = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega"
    )
    train = ["alpha beta gamma delta epsilon zeta eta theta extra trailing words"]
    rows = ngram_overlap([train[0]], [long_eval], n=8, threshold=0.9)
    assert rows == []


def test_ngram_overlap_skips_short_eval_texts():
    # An eval text shorter than n has zero n-grams and must be skipped silently.
    train = ["a b c d e f g h i j k l"]
    eval_texts = ["too short"]
    rows = ngram_overlap(train, eval_texts, n=8, threshold=0.4)
    assert rows == []
