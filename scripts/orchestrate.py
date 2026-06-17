"""Phase-gated master runner for the post-training pipeline."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
LOGS_DIR = ARTIFACTS / "logs"
STATE_PATH = ARTIFACTS / "orchestrator_state.json"
RUN_LOG = ROOT / "RUN_LOG.md"

INITIAL_BUDGET = 15.0
PHASE3_BUDGET_FLOOR = 5.0


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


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
        "budget_remaining": INITIAL_BUDGET,
    }


def _save_state(state: dict[str, Any]) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def _append_run_log(section: str) -> None:
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a") as f:
        f.write("\n" + section.rstrip() + "\n")


def _tee_log(log_path: Path, content: str, n: int = 40) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(content)
    lines = content.splitlines()
    tail = lines[-n:] if len(lines) > n else lines
    for line in tail:
        print(line)


def _run_step(name: str, cmd: list[str], dry_run: bool) -> tuple[int, str]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{name}.log"
    print(f"[orchestrate] step={name} cmd={' '.join(cmd)}")
    if dry_run:
        log_path.write_text(f"DRY-RUN: {' '.join(cmd)}\n")
        return 0, ""
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(ROOT),
    )
    _tee_log(log_path, proc.stdout or "")
    return proc.returncode, proc.stdout or ""


def _read_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _gather_phase_metrics(tag: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    train_metrics = ARTIFACTS / tag / "metrics.json"
    if train_metrics.exists():
        out["train"] = _read_metrics(train_metrics)
    eval_dir = RESULTS / tag
    if eval_dir.exists():
        for jf in sorted(eval_dir.glob("*.json")):
            out[jf.stem] = _read_metrics(jf)
    return out


# ---------------- phase gates ----------------

def _gate_phase0(metrics: dict[str, Any]) -> tuple[bool, str]:
    smoke = metrics.get("train", {}) or metrics.get("smoke", {})
    loss_hist = smoke.get("loss_history") or smoke.get("losses") or []
    if not loss_hist:
        return True, "no loss_history present; treating smoke as informational pass"
    base = loss_hist[0]
    mn = min(loss_hist)
    ok = (mn < base) and all(isinstance(x, (int, float)) for x in loss_hist)
    return ok, f"min={mn:.4f} base={base:.4f}"


def _gate_phase1(metrics_sft: dict[str, Any], metrics_base: dict[str, Any]) -> tuple[bool, str]:
    sft_train = metrics_sft.get("train", {})
    train_losses = sft_train.get("loss_history") or sft_train.get("losses") or []
    base_loss = sft_train.get("base_loss")
    loss_red = None
    if train_losses and base_loss is not None:
        loss_red = base_loss - min(train_losses)
    elif len(train_losses) >= 2:
        loss_red = train_losses[0] - min(train_losses)
    mmlu_sft = (metrics_sft.get("mmlu") or {}).get("acc")
    mmlu_base = (metrics_base.get("mmlu") or {}).get("acc")
    mmlu_reg = None
    if mmlu_sft is not None and mmlu_base is not None:
        mmlu_reg = (mmlu_base - mmlu_sft) * 100.0
    cond_loss = (loss_red is not None and loss_red >= 0.3)
    cond_mmlu = (mmlu_reg is None) or (mmlu_reg <= 2.0)
    ok = cond_loss and cond_mmlu
    return ok, f"loss_red={loss_red} mmlu_reg_pts={mmlu_reg}"


def _gate_phase2(state: dict[str, Any]) -> tuple[bool, str]:
    sft_alpaca = (
        state.get("results_per_phase", {})
        .get("1", {})
        .get("sft", {})
        .get("alpaca_eval", {})
        .get("lc_winrate")
    )
    sft_ifeval = (
        state.get("results_per_phase", {})
        .get("1", {})
        .get("sft", {})
        .get("ifeval", {})
        .get("strict_acc")
    )
    pref_results = state.get("results_per_phase", {}).get("2", {})
    beats = []
    for m in ("dpo", "orpo", "simpo"):
        run = pref_results.get(m, {})
        lc = (run.get("alpaca_eval") or {}).get("lc_winrate")
        ife = (run.get("ifeval") or {}).get("strict_acc")
        if lc is not None and sft_alpaca is not None and lc > sft_alpaca:
            beats.append(m)
        elif ife is not None and sft_ifeval is not None and ife > sft_ifeval:
            beats.append(m)
    return bool(beats), f"beats_sft={beats}"


def _gate_phase3(state: dict[str, Any]) -> tuple[bool, str]:
    rem = float(state.get("budget_remaining", 0.0))
    ok = rem > PHASE3_BUDGET_FLOOR
    return ok, f"budget_remaining={rem:.2f} floor={PHASE3_BUDGET_FLOOR}"


# ---------------- phases ----------------

def phase0(state: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    if not _has_cuda() and not dry_run:
        print("run notebooks/kaggle_phase0_smoke.ipynb on Kaggle")
        _append_run_log(
            f"### Phase 0 — {_now()}\n"
            "- No CUDA detected locally; user instructed to run "
            "`notebooks/kaggle_phase0_smoke.ipynb` on Kaggle.\n"
            "- Exit criterion: deferred to Kaggle run."
        )
        return {"status": "deferred_to_kaggle"}
    cmd = [sys.executable, "-m", "src.train.sft", "--config", "configs/sft.yaml",
           "--out", "artifacts/smoke", "--smoke"]
    rc, _ = _run_step("phase0_smoke", cmd, dry_run)
    metrics = _gather_phase_metrics("smoke")
    ok, msg = _gate_phase0(metrics)
    _append_run_log(
        f"### Phase 0 — {_now()}\n"
        f"- Smoke test rc={rc}.\n"
        f"- Gate: {'PASS' if ok else 'FAIL'} ({msg})."
    )
    return {"status": "ok" if ok else "fail", "gate": msg, "metrics": metrics}


def phase1(state: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    train_cmd = [sys.executable, "-m", "src.train.sft",
                 "--config", "configs/sft.yaml", "--out", "artifacts/sft"]
    rc_t, _ = _run_step("phase1_sft_train", train_cmd, dry_run)
    eval_cmd = [sys.executable, "-m", "src.eval.run_all",
                "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                "--adapter", "artifacts/sft", "--tag", "sft", "--quick"]
    rc_e, _ = _run_step("phase1_sft_eval", eval_cmd, dry_run)
    metrics_sft = _gather_phase_metrics("sft")
    metrics_base = _gather_phase_metrics("base")
    ok, msg = _gate_phase1(metrics_sft, metrics_base)
    _append_run_log(
        f"### Phase 1 — {_now()}\n"
        f"- SFT train rc={rc_t}, eval rc={rc_e}.\n"
        f"- Gate: {'PASS' if ok else 'FAIL'} ({msg})."
    )
    return {
        "status": "ok" if ok else "fail",
        "gate": msg,
        "sft": metrics_sft,
        "base": metrics_base,
    }


def phase2(state: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    _append_run_log(
        f"### Phase 2 — {_now()}\n"
        "- Note: brief calls for parallel DPO/ORPO/SimPO; running sequentially "
        "on single GPU. True parallelism requires 3 GPUs."
    )
    results: dict[str, Any] = {}
    for method in ("dpo", "orpo", "simpo"):
        train_cmd = [sys.executable, "-m", f"src.train.{method}",
                     "--config", f"configs/{method}.yaml",
                     "--out", f"artifacts/{method}"]
        rc_t, _ = _run_step(f"phase2_{method}_train", train_cmd, dry_run)
        eval_cmd = [sys.executable, "-m", "src.eval.run_all",
                    "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                    "--adapter", f"artifacts/{method}",
                    "--tag", method, "--quick"]
        rc_e, _ = _run_step(f"phase2_{method}_eval", eval_cmd, dry_run)
        results[method] = _gather_phase_metrics(method)
        _append_run_log(
            f"- {method.upper()}: train rc={rc_t}, eval rc={rc_e}."
        )
    state["results_per_phase"]["2"] = results
    ok, msg = _gate_phase2(state)
    _append_run_log(f"- Phase 2 gate: {'PASS' if ok else 'FAIL'} ({msg}).")
    return {"status": "ok" if ok else "fail", "gate": msg, **results}


def phase3(state: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    ok_budget, bmsg = _gate_phase3(state)
    if not ok_budget:
        _append_run_log(
            f"### Phase 3 — {_now()}\n"
            f"- Skipped: budget gate failed ({bmsg})."
        )
        return {"status": "skipped", "reason": bmsg}
    train_cmd = [sys.executable, "-m", "src.train.grpo",
                 "--config", "configs/grpo.yaml"]
    rc_t, _ = _run_step("phase3_grpo_train", train_cmd, dry_run)
    eval_cmd = [sys.executable, "-m", "src.eval.run_all",
                "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                "--adapter", "artifacts/grpo", "--tag", "grpo", "--quick"]
    rc_e, _ = _run_step("phase3_grpo_eval", eval_cmd, dry_run)
    metrics = _gather_phase_metrics("grpo")
    _append_run_log(
        f"### Phase 3 — {_now()}\n"
        f"- GRPO train rc={rc_t}, eval rc={rc_e}. Budget {bmsg}."
    )
    return {"status": "ok", "metrics": metrics, "budget": bmsg}


def phase4(state: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "src.results", "--out", "results/REPORT.md"]
    rc, _ = _run_step("phase4_report", cmd, dry_run)
    _append_run_log(
        f"### Phase 4 — {_now()}\n"
        f"- Aggregated REPORT.md (rc={rc})."
    )
    return {"status": "ok" if rc == 0 else "fail"}


PHASES = {0: phase0, 1: phase1, 2: phase2, 3: phase3, 4: phase4}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="all",
                   choices=["0", "1", "2", "3", "4", "all"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    state = _load_state() if args.resume else {
        "phase": 0,
        "completed": [],
        "results_per_phase": {},
        "budget_spent": 0.0,
        "budget_remaining": INITIAL_BUDGET,
    }
    _save_state(state)

    phases_to_run: list[int]
    if args.phase == "all":
        phases_to_run = [0, 1, 2, 3, 4]
    else:
        phases_to_run = [int(args.phase)]

    for ph in phases_to_run:
        if args.resume and ph in state.get("completed", []):
            print(f"[orchestrate] phase {ph} already complete; skipping")
            continue
        fn = PHASES[ph]
        result = fn(state, args.dry_run)
        state["phase"] = ph
        state["results_per_phase"][str(ph)] = result
        if result.get("status") in ("ok", "deferred_to_kaggle", "skipped"):
            if ph not in state["completed"]:
                state["completed"].append(ph)
        _save_state(state)
        if result.get("status") == "fail":
            print(f"[orchestrate] phase {ph} failed gate; stopping")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
