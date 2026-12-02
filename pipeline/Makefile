# Post-training pipeline — top-level Makefile
#
# Use tab indentation (Make requirement). The PY variable is python3 because
# macOS ships python2 as `python`.

PY         := python3
PYTHONPATH := $(CURDIR)
export PYTHONPATH

.PHONY: help install preflight preflight-cuda eda baseline \
        phase0 phase1 phase2 phase3 phase4 all dry-run \
        agentic test report clean-cache tree

help:
	@echo "Post-training pipeline targets:"
	@echo "  make install         Install Python deps and editable package."
	@echo "  make preflight       Run environment / hardware preflight checks."
	@echo "  make preflight-cuda  Preflight with --require-cuda."
	@echo "  make eda             Run EDA report on the dataset."
	@echo "  make baseline        Quick baseline eval on the unmodified model."
	@echo "  make phase0          Phase 0 — smoke / sanity."
	@echo "  make phase1          Phase 1 — SFT."
	@echo "  make phase2          Phase 2 — preference optimization (DPO/ORPO/SimPO)."
	@echo "  make phase3          Phase 3 — optional GRPO."
	@echo "  make phase4          Phase 4 — eval + report."
	@echo "  make all             Run all phases in sequence."
	@echo "  make dry-run         Plan all phases without executing trainers."
	@echo "  make agentic         Run the agentic experiment runner (3 experiments)."
	@echo "  make test            Run pytest."
	@echo "  make report          Regenerate results/REPORT.md."
	@echo "  make clean-cache     Delete judge cache (prompts for confirmation)."
	@echo "  make tree            Print the file tree."

install:
	pip install -r requirements.txt
	pip install -e .

preflight:
	$(PY) infra/preflight.py

preflight-cuda:
	$(PY) infra/preflight.py --require-cuda

eda:
	$(PY) -m src.data.eda_report

baseline:
	$(PY) scripts/eval_baseline.py --quick

phase0:
	$(PY) scripts/orchestrate.py --phase 0

phase1:
	$(PY) scripts/orchestrate.py --phase 1

phase2:
	$(PY) scripts/orchestrate.py --phase 2

phase3:
	$(PY) scripts/orchestrate.py --phase 3

phase4:
	$(PY) scripts/orchestrate.py --phase 4

all:
	$(PY) scripts/orchestrate.py --phase all

dry-run:
	$(PY) scripts/orchestrate.py --phase all --dry-run

agentic:
	$(PY) -m src.agentic.runner --max-experiments 3

test:
	pytest -q tests/

report:
	$(PY) -m src.results --out results/REPORT.md

clean-cache:
	@echo "About to delete artifacts/judge_cache/ (training artifacts will NOT be touched)."
	@read -p "Proceed? [y/N] " ans; \
	if [ "$$ans" = "y" ] || [ "$$ans" = "Y" ]; then \
		rm -rf artifacts/judge_cache/; \
		echo "Deleted artifacts/judge_cache/."; \
	else \
		echo "Aborted."; \
	fi

tree:
	@command -v tree >/dev/null 2>&1 && \
		tree -I '__pycache__|.venv|venv|wandb|.ipynb_checkpoints|*.pt|*.bin|judge_cache|*_ckpt' -L 3 || \
		find . -maxdepth 3 \
			-not -path '*/__pycache__*' \
			-not -path '*/.venv*' \
			-not -path '*/venv*' \
			-not -path '*/wandb*' \
			-not -path '*/.ipynb_checkpoints*' \
			-not -path '*/judge_cache*' \
			-not -path '*_ckpt*' \
			-print
