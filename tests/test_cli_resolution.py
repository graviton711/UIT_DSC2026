"""Test resolution 3 tầng (CLI flag > config > default) trong cli.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from legal.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]


def _parse_ir(argv: list[str]):
    parser = build_parser()
    return parser.parse_args(["--task", "ir", *argv])


def test_train_transformer_no_flags_defaults(tmp_path: Path) -> None:
    """Không config, không flag → default cũ (backward-compat benchmark steps)."""
    args = _parse_ir(["train-transformer", "--pairs", "p", "--output", "o"])
    assert args.max_length is None  # command sẽ resolve về 768
    assert args.batch_size is None
    assert args.gradient_checkpointing is None
    assert args.max_steps is None


def test_mine_negatives_defaults_match_chain_recipe() -> None:
    """Default parser phải = recipe chain dùng (15/0) — default 12/2 cũ đã stale,
    bare-run ra số khác chain-run (20/09)."""
    args = _parse_ir(["mine-negatives", "--config", str(ROOT / "configs" / "production.yaml")])
    assert args.negatives == 15
    assert args.random == 0


def test_train_transformer_config_optional() -> None:
    """--config giờ là optional (legacy benchmark steps không truyền vẫn chạy)."""
    args = _parse_ir(["train-transformer", "--pairs", "p", "--output", "o"])
    assert getattr(args, "config", None) is None


def test_evaluate_rankings_out_tri_state() -> None:
    """--rankings-out absent → resolve từ config output.rankings_out."""
    args = _parse_ir(["evaluate", "--config", "configs/production.yaml"])
    assert args.rankings_out is None  # command resolve từ config
    assert args.questions is None  # command resolve từ config data.dev_questions


def test_validate_submission_tri_state() -> None:
    """--submission absent → command tự suy theo config output.submission."""
    args = _parse_ir(["validate", "--config", "configs/production.yaml"])
    assert args.submission is None


def test_mine_output_tri_state() -> None:
    """--output absent → command resolve từ config training.pairs_path."""
    args = _parse_ir(["mine-negatives", "--config", "configs/production.yaml"])
    assert args.output is None


def test_evaluate_candidates_questions_ranks_out_flags() -> None:
    """Đo window-depth: --questions (dev có nhãn) + --ranks-out (dump top-N ids)."""
    args = _parse_ir(["evaluate-candidates", "--config", "configs/production.yaml"])
    assert args.cutoffs is None
    assert args.questions is None
    assert args.ranks_out is None
    args = _parse_ir([
        "evaluate-candidates", "--config", "configs/production.yaml",
        "--questions", "data/legalir/dev_500.json",
        "--ranks-out", "artifacts/window_ranks_dev.json",
        "--cutoffs", "40,60,80",
    ])
    assert args.questions == "data/legalir/dev_500.json"
    assert args.ranks_out == "artifacts/window_ranks_dev.json"
    assert args.cutoffs == "40,60,80"


def test_train_transformer_resolves_nested_config_keys(monkeypatch) -> None:
    """Regression 05/09: command_ir_train_transformer phải tự resolve
    training.* từ config lồng nhau (resolve() cũ tra key chấm bằng `in config`
    top-level → luôn default → smoke crash 'cần --pairs/--output'). Test gọi
    COMMAND THẬT với train được mock — mirror logic trong test không bắt được
    bug này."""
    import legal.cli as cli_mod

    captured: dict = {}

    def fake_train(pairs, output, **kwargs):
        captured["pairs"] = pairs
        captured["output"] = output
        captured.update(kwargs)

    monkeypatch.setattr(cli_mod, "train_transformer_reranker", fake_train)
    args = _parse_ir(["train-transformer", "--config", "configs/production.yaml"])
    cli_mod.command_ir_train_transformer(args)
    assert captured["pairs"] == "artifacts/training_pairs_v3.jsonl"
    assert captured["output"] == "artifacts/models/reranker-lora"
    assert captured["base_model"] == "BAAI/bge-reranker-v2-m3"
    assert captured["max_length"] == 2048
    assert captured["batch_size"] == 8
    assert captured["max_steps"] == 2351
    assert captured["gradient_checkpointing"] is False  # 20/09: tắt GC (phase 1 tăng tốc)
    assert captured["seed"] == 2026  # fix 14/09: seed từ config, không default câm


def test_train_transformer_flags_override_config(monkeypatch) -> None:
    """Tri-state: flag CLI thắng config."""
    import legal.cli as cli_mod

    captured: dict = {}

    def fake_train(pairs, output, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli_mod, "train_transformer_reranker", fake_train)
    args = _parse_ir([
        "train-transformer", "--config", "configs/production.yaml",
        "--max-steps", "10",
    ])
    cli_mod.command_ir_train_transformer(args)
    assert captured["max_steps"] == 10  # flag đè 2351


def test_train_transformer_no_seed_no_config_fails(monkeypatch, tmp_path: Path) -> None:
    """Fix 14/09: không --seed mà config thiếu seed → lỗi ngay, không train câm."""
    import legal.cli as cli_mod

    def fake_train(*a, **k):
        raise AssertionError("không được train khi thiếu seed")

    monkeypatch.setattr(cli_mod, "train_transformer_reranker", fake_train)
    cfg = tmp_path / "noseed.yaml"
    cfg.write_text("training: {}\n", encoding="utf-8")
    args = _parse_ir(["train-transformer", "--config", str(cfg),
                      "--pairs", "p", "--output", "o"])
    with pytest.raises(ValueError, match="seed"):
        cli_mod.command_ir_train_transformer(args)


def test_train_transformer_config_resolves_via_command_path() -> None:
    """Parser + config production: command có đủ pairs/output mà không cần flag."""
    args = _parse_ir(["train-transformer", "--config", "configs/production.yaml"])
    assert args.pairs is None and args.output is None  # đến từ config
    assert getattr(args, "config", None) == "configs/production.yaml"
