"""Agentic experiment runner: propose -> patch yaml -> train -> eval -> log."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None  # type: ignore

from src.agentic.loop import propose_next_experiment

ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
AGENTIC_DIR = ARTIFACTS / "agentic"
LOGS_DIR = ARTIFACTS / "logs"
STATE_PATH = ARTIFACTS / "orchestrator_state.json"
RUN_LOG = ROOT / "RUN_LOG.md"
CONFIGS = ROOT / "configs"


def _now() -> str:
    return dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def _load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            pass
    return {
        "phase": 0,
        "completed": [],
        "results_per_phase": {},
        "budget_spent": 0.0,
        "budget_remaining": 15.0,
        "agentic_experiments": [],
    }


def _save_state(state: dict[str, Any]) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def _append_run_log(section: str) -> None:
    with RUN_LOG.open("a") as f:
        f.write("\n" + section.rstrip() + "\n")


def _flatten_to_nested(overrides: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in overrides.items():
        parts = k.split(".")
        cur = out
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out


def _deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _patch_yaml(base_name: str, overrides: dict[str, Any], idx: int) -> Path:
    AGENTIC_DIR.mkdir(parents=True, exist_ok=True)
    base_path = CONFIGS / f"{base_name}.yaml"
    if yaml is None:
        raise RuntimeError("pyyaml required to patch configs")
    base_cfg = yaml.safe_load(base_path.read_text()) if base_path.exists() else {}
    nested = _flatten_to_nested(overrides)
    patched = _deep_merge(base_cfg or {}, nested)
    out_path = AGENTIC_DIR / f"exp_{idx}.yaml"
    out_path.write_text(yaml.safe_dump(patched, sort_keys=False))
    return out_path


def _tee_log(log_path: Path, content: str, n: int = 40) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(content)
    lines = (content or "").splitlines()
    for line in lines[-n:]:
        print(line)


def _run(name: str, cmd: list[str]) -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[agentic] step={name} cmd={' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(ROOT),
    )
    _tee_log(LOGS_DIR / f"{name}.log", proc.stdout or "")
    return proc.returncode


def _aggregate_state_for_loop(state: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for phase_results in state.get("results_per_phase", {}).values():
        if not isinstance(phase_results, dict):
            continue
        for tag, payload in phase_results.items():
            if tag in ("status", "gate", "reason", "metrics", "budget"):
                continue
            if isinstance(payload, dict):
                flat[tag] = payload
    return flat


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-experiments", type=int, default=3)
    p.add_argument("--budget-cap", type=float, default=15.0)
    args = p.parse_args()

    state = _load_state()
    state.setdefault("agentic_experiments", [])

    for i in range(args.max_experiments):
        if state.get("budget_spent", 0.0) >= args.budget_cap:
            print(f"[agentic] budget cap reached: spent={state['budget_spent']}")
            break
        aggregated = _aggregate_state_for_loop(state)
        proposal = propose_next_experiment(aggregated)
        if proposal is None:
            print("[agentic] no proposal; stopping")
            break

        idx = len(state["agentic_experiments"]) + 1
        tag = f"agentic_{idx}"
        base = proposal.get("base_config")
        overrides = proposal.get("overrides", {})
        rationale = proposal.get("rationale", "")

        _append_run_log(
            f"### Agentic exp {idx} — {_now()}\n"
            f"- Rule: {proposal.get('rule')}\n"
            f"- Base: {base}\n"
            f"- Overrides: {json.dumps(overrides)}\n"
            f"- Rationale: {rationale}"
        )

        if base is None:
            state["agentic_experiments"].append(
                {"idx": idx, "proposal": proposal, "status": "meta_only"}
            )
            _save_state(state)
            continue

        cfg_path = _patch_yaml(base, overrides, idx)
        train_cmd = [sys.executable, "-m", f"src.train.{base}",
                     "--config", str(cfg_path),
                     "--out", f"artifacts/{tag}"]
        rc_t = _run(f"{tag}_train", train_cmd)
        eval_cmd = [sys.executable, "-m", "src.eval.run_all",
                    "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                    "--adapter", f"artifacts/{tag}",
                    "--tag", tag, "--quick"]
        rc_e = _run(f"{tag}_eval", eval_cmd)

        state["agentic_experiments"].append({
            "idx": idx,
            "tag": tag,
            "proposal": proposal,
            "rc_train": rc_t,
            "rc_eval": rc_e,
        })
        _save_state(state)
        _append_run_log(
            f"- {tag}: train rc={rc_t}, eval rc={rc_e}."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
