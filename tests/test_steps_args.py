import importlib.util
from pathlib import Path

import pytest

from legal.cli import build_parser

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
_KAGGLE_CLI = SCRIPTS_DIR / "kaggle_cli.py"


def _load_steps() -> dict:
    spec = importlib.util.spec_from_file_location("kaggle_cli_mod", _KAGGLE_CLI)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.STEPS


STEPS = _load_steps()

# Pseudo-commands — runtime intercept (kaggle_runtime.run_job) chạy script
# độc lập, không đi qua legal.cli parser.
PSEUDO_COMMANDS = {
    "migrate-datasets",
    "train-ltr",
    "tune-ltr",
    "check-ensemble-oof",
    "eval-candidates-dev",
    "retrieve-candidates",
    "score-zeroshot",
    "mine-pairs",
}


@pytest.mark.parametrize("step", sorted(STEPS))
def test_step_args_parse(step):
    module, args, *_ = STEPS[step]
    if args.split()[0] in PSEUDO_COMMANDS:
        pytest.skip("pseudo-command — runtime intercept, không qua legal.cli parser")
    parser = build_parser()
    try:
        parser.parse_args(["--task", module, *args.split()])
    except SystemExit as exc:
        pytest.fail(f"Step '{step}' có args không parse được: {args} (exit {exc.code})")
