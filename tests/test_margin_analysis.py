import importlib.util
from pathlib import Path


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "margin_analysis.py"
    spec = importlib.util.spec_from_file_location("margin_analysis_mod", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_MOD = _load()


def test_gap_and_bucket():
    rankings = {
        "q1": [
            {"document_id": "a", "score": 0.9},
            {"document_id": "gold1", "score": 0.87},
        ],
        "q2": [
            {"document_id": "x", "score": 0.9},
            *[{"document_id": f"f{i}", "score": 0.9 - 0.01 * i} for i in range(1, 9)],
            {"document_id": "gold2", "score": 0.5},
        ],
        "q3": [{"document_id": "gold3", "score": 0.9}],
        "q4": [{"document_id": "nope", "score": 0.9}],
    }
    gold = {"q1": {"gold1"}, "q2": {"gold2"}, "q3": {"gold3"}, "q4": {"gold4"}}
    stats = _MOD.analyze_margins(rankings, gold, blend=0.25)
    assert stats["n_gold_top1"] == 1
    assert stats["n_gold_outside"] == 1
    assert len(stats["buckets"]["rank_2_5"]) == 1
    assert abs(stats["buckets"]["rank_2_5"][0] - 0.03) < 1e-9
    assert len(stats["buckets"]["rank_6_20"]) == 1
    # needed = 0.03 / 0.75 = 0.04 <= 0.05 ; 0.4/0.75 > 0.2
    assert stats["flip_at"]["<=0.05"] == 1
    assert stats["flip_at"]["<=0.20"] == 1
