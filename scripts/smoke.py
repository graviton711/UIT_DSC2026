from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IR_CONFIG = "configs/ir_smoke.yaml"
QA_CONFIG = "configs/qa_smoke.yaml"
IR_SUBMISSION = "submissions/ir/submission.zip"
QA_SUBMISSION = "submissions/qa/submission.zip"

STEPS = [
    ["-m", "legal.ir.cli", "inspect", "--config", IR_CONFIG],
    ["-m", "legal.ir.cli", "cross-validate", "--config", IR_CONFIG, "--folds", "4"],
    ["-m", "legal.ir.cli", "train-feature", "--config", IR_CONFIG],
    ["-m", "legal.ir.cli", "evaluate", "--config", IR_CONFIG],
    ["-m", "legal.ir.cli", "predict", "--config", IR_CONFIG],
    ["-m", "legal.ir.cli", "validate", "--config", IR_CONFIG, "--submission", IR_SUBMISSION],
    ["-m", "legal.qa.cli", "inspect", "--config", QA_CONFIG],
    ["-m", "legal.qa.cli", "evaluate", "--config", QA_CONFIG],
    ["-m", "legal.qa.cli", "predict", "--config", QA_CONFIG],
    ["-m", "legal.qa.cli", "validate", "--config", QA_CONFIG, "--submission", QA_SUBMISSION],
    ["-m", "legal.qa.cli", "prepare-sft", "--config", QA_CONFIG],
]


def main() -> None:
    failed = False
    for index, step in enumerate(STEPS, start=1):
        print(f"\n[{index}/{len(STEPS)}] python {' '.join(step)}")
        result = subprocess.run([sys.executable, *step], cwd=PROJECT_ROOT, check=False)
        if result.returncode != 0:
            failed = True
            print(f"FAILED: {' '.join(step)}")
    if failed:
        raise SystemExit(1)
    print("\nSmoke test passed")


if __name__ == "__main__":
    main()
