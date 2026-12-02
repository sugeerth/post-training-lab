"""Disk-cached judge wrapper for pairwise and pointwise LLM-as-judge evaluation.

Routes through OpenRouter. Configurable via `JUDGE_MODEL` env var
(default: `gpt-4o-mini`). Set `JUDGE_DRY_RUN=1` to bypass network calls and
return deterministic stubs (useful for unit tests / offline development).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

try:
    import requests  # type: ignore
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "judge_cache requires the `requests` package. Install with `pip install requests`."
    ) from e


_CACHE_DIR = Path("artifacts/judge_cache")
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_DEFAULT_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

PAIRWISE_TEMPLATE_V1 = """You are an impartial judge evaluating two AI assistant responses to a user prompt.
Compare the responses for helpfulness, correctness, depth, and clarity.

[User Prompt]
{prompt}

[Response A]
{completion_a}

[Response B]
{completion_b}

After comparing, output ONLY one of: A, B, or Tie on the final line.
Briefly explain your reasoning first (<= 4 sentences), then on the last line write:
Verdict: <A|B|Tie>
"""

POINTWISE_TEMPLATE_V1 = """You are an impartial judge scoring a single AI assistant response to a user prompt.
Score the response on the criterion: {criterion}.
Use an integer scale 1 (poor) to 10 (excellent).

[User Prompt]
{prompt}

[Response]
{completion}

After a brief justification (<= 3 sentences), on the final line write:
Score: <integer 1-10>
"""


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _ensure_cache_dir() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _cache_path(key: str) -> Path:
    return _CACHE_DIR / f"{key}.json"


def _read_cache(key: str) -> dict | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _write_cache(key: str, value: dict) -> None:
    _ensure_cache_dir()
    _cache_path(key).write_text(json.dumps(value, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# OpenRouter call
# ---------------------------------------------------------------------------

def _call_openrouter(model: str, prompt: str, *, max_tokens: int = 512,
                    temperature: float = 0.0, retries: int = 3) -> dict:
    """POST a single-message chat completion to OpenRouter and return the raw JSON."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY env var is not set. "
            "Set it, or set JUDGE_DRY_RUN=1 to use deterministic stub responses."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Optional OpenRouter attribution headers; harmless if unset.
        "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "https://localhost"),
        "X-Title": os.environ.get("OPENROUTER_TITLE", "post-training-eval"),
    }
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.post(_OPENROUTER_URL, headers=headers, json=body, timeout=120)
            if r.status_code == 200:
                return r.json()
            # Retry on 5xx / 429
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"OpenRouter HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"OpenRouter HTTP {r.status_code}: {r.text[:500]}")
        except requests.RequestException as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenRouter call failed after {retries} retries: {last_err}")


def _extract_text(resp: dict) -> str:
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

_VERDICT_RE = re.compile(r"verdict\s*:\s*(a|b|tie)\b", re.IGNORECASE)
_SCORE_RE = re.compile(r"score\s*:\s*(\d+)", re.IGNORECASE)


def _parse_pairwise(text: str) -> str:
    m = _VERDICT_RE.search(text)
    if m:
        v = m.group(1).lower()
        return "a" if v == "a" else "b" if v == "b" else "tie"
    # Fallback: scan last line.
    last = text.strip().splitlines()[-1].strip().lower() if text.strip() else ""
    if last in ("a", "b"):
        return last
    if "tie" in last:
        return "tie"
    return "tie"


def _parse_score(text: str, default: int = 5) -> int:
    matches = list(_SCORE_RE.finditer(text))
    if matches:
        try:
            v = int(matches[-1].group(1))
            return max(1, min(10, v))
        except ValueError:
            pass
    # Fallback: last integer in text.
    nums = re.findall(r"\b(10|[1-9])\b", text)
    if nums:
        try:
            return max(1, min(10, int(nums[-1])))
        except ValueError:
            pass
    return default


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def judge_pairwise(
    prompt: str,
    completion_a: str,
    completion_b: str,
    *,
    model: str | None = None,
    template_version: str = "v1",
) -> dict[str, Any]:
    """Run a pairwise judgement; returns {"winner", "raw", "cached"}."""
    model = model or _DEFAULT_MODEL
    if template_version != "v1":
        raise ValueError(f"Unknown pairwise template version: {template_version}")

    judge_prompt = PAIRWISE_TEMPLATE_V1.format(
        prompt=prompt, completion_a=completion_a, completion_b=completion_b
    )
    key = _cache_key(model, judge_prompt, completion_a, completion_b, template_version)
    cached = _read_cache(key)
    if cached is not None:
        cached["cached"] = True
        return cached

    if os.environ.get("JUDGE_DRY_RUN") == "1":
        result = {"winner": "tie", "raw": "DRY_RUN", "cached": False}
        _write_cache(key, result)
        return result

    resp = _call_openrouter(model, judge_prompt, max_tokens=512, temperature=0.0)
    text = _extract_text(resp)
    winner = _parse_pairwise(text)
    result = {"winner": winner, "raw": text, "cached": False}
    _write_cache(key, result)
    return result


def judge_score(
    prompt: str,
    completion: str,
    criterion: str = "helpfulness",
    *,
    model: str | None = None,
    template_version: str = "v1",
) -> int:
    """Run a pointwise 1-10 score; returns an int."""
    model = model or _DEFAULT_MODEL
    if template_version != "v1":
        raise ValueError(f"Unknown pointwise template version: {template_version}")

    judge_prompt = POINTWISE_TEMPLATE_V1.format(
        prompt=prompt, completion=completion, criterion=criterion
    )
    # Distinguish pointwise vs pairwise in the key by including criterion.
    key = _cache_key(model, judge_prompt, completion, criterion, template_version, "pointwise")
    cached = _read_cache(key)
    if cached is not None:
        return int(cached.get("score", 5))

    if os.environ.get("JUDGE_DRY_RUN") == "1":
        score = 5
        _write_cache(key, {"score": score, "raw": "DRY_RUN", "cached": False})
        return score

    resp = _call_openrouter(model, judge_prompt, max_tokens=256, temperature=0.0)
    text = _extract_text(resp)
    score = _parse_score(text)
    _write_cache(key, {"score": score, "raw": text, "cached": False})
    return score


__all__ = ["judge_pairwise", "judge_score"]
