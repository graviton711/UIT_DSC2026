"""Test scripts/llm_score_probe.py — hàm thuần (parse/gate/shuffle).

Gate pre-registered của probe (docs/benchmark.md §8) được khóa bởi test này:
đổi ngưỡng gate mà không sửa test = fail CI.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_probe():
    spec = importlib.util.spec_from_file_location(
        "llm_score_probe", ROOT / "scripts" / "llm_score_probe.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestParseScore:
    def test_valid_json_score(self) -> None:
        probe = _load_probe()
        score, ok = probe.parse_score('<think>phân tích</think>\n{"score": 0.8}')
        assert ok and score == 0.8

    def test_json_outside_range_counted_fail(self) -> None:
        probe = _load_probe()
        score, ok = probe.parse_score('<think>x</think>\n{"score": 1.5}')
        assert not ok and score == 1.0  # clamp nhưng parse_ok=False

    def test_fallback_last_float_in_tail(self) -> None:
        probe = _load_probe()
        score, ok = probe.parse_score('<think>x</think>\nĐiểm của văn bản: 0.6')
        assert ok and score == 0.6

    def test_fallback_ignores_years_and_article_numbers(self) -> None:
        probe = _load_probe()
        result = probe.parse_score(
            '<think>x</think>\nTheo Điều 14 Nghị định 136/2020 năm 2020 — đạt')
        assert result == (None, False)

    def test_garbage_returns_none(self) -> None:
        probe = _load_probe()
        assert probe.parse_score('<think>x</think>\nkhông có số nào cả') == (None, False)

    def test_missing_think_block_fails(self) -> None:
        probe = _load_probe()
        score, ok = probe.parse_score('{"score": 0.9}')
        assert not ok and score is None

    def test_zero_and_one_accepted(self) -> None:
        probe = _load_probe()
        for text, expected in (('<think>x</think>{"score": 0}', 0.0),
                               ('<think>x</think>{"score": 1.0}', 1.0)):
            score, ok = probe.parse_score(text)
            assert ok and score == expected


class TestShuffleWindow:
    def test_deterministic_same_seed(self) -> None:
        probe = _load_probe()
        docs = [str(i) for i in range(20)]
        assert probe.shuffle_window(docs, seed=123) == probe.shuffle_window(docs, seed=123)

    def test_same_multiset(self) -> None:
        import collections

        probe = _load_probe()
        docs = [str(i) for i in range(20)]
        assert collections.Counter(probe.shuffle_window(docs, seed=7)) == collections.Counter(docs)

    def test_seed_changes_order(self) -> None:
        probe = _load_probe()
        docs = [str(i) for i in range(20)]
        assert probe.shuffle_window(docs, seed=1) != probe.shuffle_window(docs, seed=2)


class TestSelectPopulation:
    """Phân loại quần thể: miss/control theo gold vs champion top-5."""

    @staticmethod
    def _make_rankings() -> dict[str, list]:
        return {
            "1": [{"document_id": d} for d in ["11", "12", "13", "14", "15", "16"]],
            "2": [{"document_id": d} for d in ["21", "22", "23", "24", "25", "26"]],
            "3": [{"document_id": d} for d in ["31", "32", "33", "34", "35", "36"]],
            "4": [{"document_id": d} for d in ["41", "42", "43", "44", "45", "46"]],
        }

    def test_classification_counts(self) -> None:
        probe = _load_probe()
        gold_map = {"1": {"16"}, "2": {"22"}, "3": {"99"}}
        miss, gate, ctrl, pool = probe.select_population(
            self._make_rankings(), gold_map, k=6, n_controls=1)
        # 1: gold@6 = miss | 2: gold@1 = control | 3: gold ngoài top-6 = bỏ | 4: không gold
        assert [q for q, _ in miss] == ["1"]
        assert ctrl == ["2"] and pool == 1
        assert gate == miss

    def test_known_confound_excluded_from_gate(self) -> None:
        probe = _load_probe()
        real_confound = probe.KNOWN_CONFOUND
        probe.KNOWN_CONFOUND = {"1"}
        try:
            # 1 = miss confound (gold@6), 3 = miss sạch (gold@6 của doc 36)
            gold_map = {"1": {"16"}, "3": {"36"}, "2": {"21"}}
            miss, gate, _ctrl, _pool = probe.select_population(
                self._make_rankings(), gold_map, k=6, n_controls=1)
            assert [q for q, _ in miss] == ["1", "3"]
            assert [q for q, _ in gate] == ["3"]  # 1 bị loại khỏi gate
        finally:
            probe.KNOWN_CONFOUND = real_confound

    def test_empty_population_fails_loud(self) -> None:
        import pytest
        probe = _load_probe()
        with pytest.raises(RuntimeError, match="rỗng"):
            probe.select_population(self._make_rankings(), {}, k=6, n_controls=1)

    def test_outside_gold_excluded(self) -> None:
        probe = _load_probe()
        # gold@6 với k=5 → ngoài window, không phải miss gate
        gold_map = {"1": {"16"}, "2": {"22"}}
        miss, gate, ctrl, pool = probe.select_population(
            self._make_rankings(), gold_map, k=5, n_controls=1)
        assert miss == [] and gate == []
        assert ctrl == ["2"] and pool == 1


class TestComputeGate:
    """Gate pre-registered: >=60% miss gold top-3 VÀ >=95% control gold top-3;
    parse_fail_rate > 10% → INVALID."""

    def test_alive(self) -> None:
        probe = _load_probe()
        miss = [1] * 14 + [5] * 9          # 14/23 = 60.9% >= 60%
        ctrl = [1] * 19 + [5]              # 19/20 = 95%
        assert "ALIVE" in probe.compute_gate(miss, ctrl, 0.0)

    def test_kill_below_miss_ratio(self) -> None:
        probe = _load_probe()
        miss = [1] * 13 + [5] * 10         # 13/23 = 56.5% < 60%
        ctrl = [1] * 20
        assert "KILL" in probe.compute_gate(miss, ctrl, 0.0)

    def test_kill_below_control_ratio(self) -> None:
        probe = _load_probe()
        miss = [1] * 23
        ctrl = [1] * 18 + [5] * 2          # 18/20 < 95%
        assert "KILL" in probe.compute_gate(miss, ctrl, 0.0)

    def test_invalid_on_high_parse_fail(self) -> None:
        probe = _load_probe()
        assert "INVALID" in probe.compute_gate([1] * 23, [1] * 20, 0.11)

    def test_none_rank_excluded_from_miss_denominator(self) -> None:
        probe = _load_probe()
        # 12/20 eligible đạt = 60% (None bị loại khỏi mẫu số)
        miss = [1] * 12 + [5] * 8 + [None] * 3
        ctrl = [1] * 20
        assert "ALIVE" in probe.compute_gate(miss, ctrl, 0.0)
