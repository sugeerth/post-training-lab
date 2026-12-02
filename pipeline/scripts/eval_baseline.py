#!/usr/bin/env python3
"""Run the full eval battery on the unmodified base model.

Produces the "before" numbers used for delta comparisons after each
training phase. Just shells out to `src.eval.run_all` with the base
model and a known tag, then verifies a results JSON was produced.

CLI:
    python scripts/eval_baseline.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TAG = "base"
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def _find_results_json(tag: str) -> Path | None:
    """Find the most recently produced results JSON for the given tag."""
    if not RESULTS_DIR.exists():
        return None
    candidates = []
    # Common layouts: results/<tag>.json, results/<tag>/results.json,
    # results/<tag>_*.json
    for pat in (f"{tag}.json", f"{tag}/results.json", f"{tag}_*.json", f"{tag}/*.json"):
        candidates.extend(RESULTS_DIR.glob(pat))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Pass --quick through to src.eval.run_all (smaller sample limits).",
    )
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "-m",
        "src.eval.run_all",
        "--model",
        BASE_MODEL,
        "--tag",
        TAG,
    ]
    if args.quick:
        cmd.append("--quick")

    env = os.environ.copy()
    # Make sure repo root is importable.
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )

    print(f"[eval_baseline] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        print(
            f"[eval_baseline] ERROR: src.eval.run_all exited with code "
            f"{proc.returncode}",
            file=sys.stderr,
        )
        return proc.returncode

    results_path = _find_results_json(TAG)
    if results_path is None:
        print(
            "[eval_baseline] ERROR: no results JSON found under "
            f"{RESULTS_DIR} for tag '{TAG}'.",
            file=sys.stderr,
        )
        return 2

    try:
        with results_path.open("r") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(
            f"[eval_baseline] ERROR: failed to read/parse {results_path}: {e}",
            file=sys.stderr,
        )
        return 3

    if not isinstance(data, (dict, list)) or not data:
        print(
            f"[eval_baseline] ERROR: results JSON {results_path} is empty or "
            "malformed.",
            file=sys.stderr,
        )
        return 4

    print(f"[eval_baseline] OK: wrote {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
