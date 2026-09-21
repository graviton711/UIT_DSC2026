import pytest

from legal.training.reranker import (
    LISTWISE_LOSSES,
    ST_LAMBDA_PINNED,
    TRAIN_DEFAULTS,
    _assert_no_leak,
    _best_checkpoint_args,
    _cap_pairs_per_question,
    _doc_lambda_loss_class,
    _split_eval,
    _to_bce_rows,
    _to_doc_listwise_rows,
    _to_listwise_rows,
    _upsample_multi_gold,
    cuda_supports_bf16,
    train_transformer_reranker,
)


def _row(qid: str, label: int, score: float) -> dict:
    return {"question_id": qid, "label": label, "retrieval_score": score}


ROWS = [
    _row("q1", 0, 0.0),
    _row("q1", 1, 0.5),
    _row("q1", 0, 0.4),
    _row("q1", 0, 0.3),
    _row("q2", 0, 0.0),
    _row("q2", 1, 0.6),
    _row("q2", 0, 0.45),
    _row("q2", 1, 0.55),
]


def test_cap_keeps_hard_and_random_separately():
    kept = _cap_pairs_per_question(ROWS, pos_per_question=1, neg_hard_per_question=1, neg_random_per_question=1)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q1", 1, 0.5),
        ("q1", 0, 0.4),
        ("q1", 0, 0.0),
        ("q2", 1, 0.6),
        ("q2", 0, 0.45),
        ("q2", 0, 0.0),
    ]


def test_cap_hard_only_drops_random_negatives():
    kept = _cap_pairs_per_question(ROWS, pos_per_question=1, neg_hard_per_question=1, neg_random_per_question=0)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q1", 1, 0.5),
        ("q1", 0, 0.4),
        ("q2", 1, 0.6),
        ("q2", 0, 0.45),
    ]


def test_cap_hard_sorts_by_retrieval_score_desc():
    rows = [
        _row("q3", 1, 0.5),
        _row("q3", 0, 0.1),
        _row("q3", 0, 0.9),
        _row("q3", 0, 0.2),
    ]
    kept = _cap_pairs_per_question(rows, pos_per_question=1, neg_hard_per_question=2, neg_random_per_question=0)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q3", 1, 0.5),
        ("q3", 0, 0.9),
        ("q3", 0, 0.2),
    ]


def test_cap_no_limits_returns_all():
    assert _cap_pairs_per_question(ROWS, None, None, None) == ROWS


def test_train_rejects_unknown_loss(tmp_path):
    with pytest.raises(ValueError, match="loss"):
        train_transformer_reranker(tmp_path / "p.jsonl", tmp_path / "o", seed=1, loss="hinge")


def test_train_rejects_max_train_samples_with_listnet(tmp_path):
    with pytest.raises(ValueError, match="max-train-samples"):
        train_transformer_reranker(
            tmp_path / "p.jsonl", tmp_path / "o", seed=1, loss="listnet", max_train_samples=10
        )


def test_train_rejects_max_train_samples_with_lambdaloss(tmp_path):
    with pytest.raises(ValueError, match="max-train-samples"):
        train_transformer_reranker(
            tmp_path / "p.jsonl", tmp_path / "o", seed=1, loss="lambdaloss", max_train_samples=10
        )


def test_listwise_losses_known():
    assert set(LISTWISE_LOSSES) == {"listnet", "lambdaloss"}


def test_assert_no_leak():
    _assert_no_leak(["q1"], ["q2"], {"q9"})
    _assert_no_leak(["q1"], ["q2"], None)
    with pytest.raises(ValueError, match="dev"):
        _assert_no_leak(["q1", "q9"], ["q2"], {"q9"})


def test_cuda_supports_bf16_matches_capability():
    # Gate sm>=80 (is_bf16_supported() nói dối trên T4) — khớp công thức thủ công.
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        assert cuda_supports_bf16() is False
    else:
        cap_major, _ = torch.cuda.get_device_capability()
        assert cuda_supports_bf16() == bool(cap_major >= 8 and torch.cuda.is_bf16_supported())


def test_cap_none_means_keep_all_not_drop():
    # Regression 19/09: None = KHÔNG cap (giữ hết), không phải "bỏ hết".
    # Tổ hợp pos=None + neg_hard=5 từng làm rơi toàn bộ positive (train 0 pos).
    kept = _cap_pairs_per_question(ROWS, pos_per_question=None, neg_hard_per_question=1, neg_random_per_question=0)
    positives = [row for row in kept if int(row["label"])]
    assert len(positives) == 3  # q1: 1, q2: 2 — giữ hết
    assert len(kept) == 5  # 3 pos + 1 hard/câu


def test_cap_zero_drops_all_of_that_kind():
    kept = _cap_pairs_per_question(ROWS, pos_per_question=0, neg_hard_per_question=1, neg_random_per_question=0)
    assert not [row for row in kept if int(row["label"])]
    assert len(kept) == 2  # mỗi câu 1 hard negative


def test_cap_hybrid_scores_survive_null_caps():
    # Regression train-v6 19/09: neg mang điểm hybrid DƯƠNG NHỎ (1/rank:
    # 1.0/0.5/0.33...) phải qua được classifier hard (> 0), không rớt vào
    # nhóm random rồi bị neg_random=0 cắt sạch (bản hardness âm cũ làm train
    # còn 32.757 pos / 0 neg, loss sập về 0).
    rows = [
        _row("q1", 1, 0.9),
        _row("q1", 0, 1.0),
        _row("q1", 0, 0.5),
        _row("q1", 0, 1.0 / 3),
        _row("q1", 0, 0.0),
    ]
    kept = _cap_pairs_per_question(rows, pos_per_question=None, neg_hard_per_question=None, neg_random_per_question=0)
    labels = [(r["question_id"], r["label"], r["retrieval_score"]) for r in kept]
    assert labels == [
        ("q1", 1, 0.9),
        ("q1", 0, 1.0),
        ("q1", 0, 0.5),
        ("q1", 0, 1.0 / 3),
    ]  # giữ hết hard (> 0), bỏ random (== 0.0)


def test_train_rejects_zero_positive_data(tmp_path):
    # BCE im lặng học "đoán 0" nếu train set toàn negative — phải fail sớm.
    pairs = tmp_path / "p.jsonl"
    rows = [
        {
            "question_id": f"q{i}",
            "label": 0,
            "retrieval_score": 0.4,
            "query": f"câu {i}",
            "passage": "đoạn",
        }
        for i in range(4)
    ]
    pairs.write_text(
        "\n".join(__import__("json").dumps(row) for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="0 positive"):
        train_transformer_reranker(pairs, tmp_path / "o", seed=1, loss="bce", eval_fraction=0.0)


def test_train_rejects_zero_negative_data(tmp_path):
    # Đối xứng guard trên: train toàn positive (bug train-v6 19/09 — hardness
    # âm rớt nhóm random, còn 32.757 pos / 0 neg) thì BCE học "luôn đoán 1",
    # loss sập về 0 trong 200 steps. Phải fail ở phút thứ 2, không đốt 4h GPU.
    pairs = tmp_path / "p.jsonl"
    rows = [
        {
            "question_id": f"q{i}",
            "label": 1,
            "retrieval_score": 0.9,
            "query": f"câu {i}",
            "passage": "đoạn",
        }
        for i in range(4)
    ]
    pairs.write_text(
        "\n".join(__import__("json").dumps(row) for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="0 negative"):
        train_transformer_reranker(pairs, tmp_path / "o", seed=1, loss="bce", eval_fraction=0.0)


def test_train_defaults_single_source():
    # Signature và cli resolve() cùng trỏ TRAIN_DEFAULTS — thêm param mà quên
    # dict (hoặc ngược lại) là fail ngay, khỏi lệch âm thầm.
    import inspect

    from legal.training import reranker as module

    params = inspect.signature(module.train_transformer_reranker).parameters
    defaulted = {
        name for name, param in params.items()
        if param.default is not inspect.Parameter.empty
    }
    assert defaulted == set(TRAIN_DEFAULTS)
    for name in defaulted:
        assert params[name].default == TRAIN_DEFAULTS[name]


def test_train_command_resolves_all_defaults(tmp_path):
    # Config gần rỗng + pairs rỗng: đi qua MỌI resolve() rồi chết ở "file rỗng"
    # (chứng minh không KeyError/AttributeError đường flag>config>default).
    import argparse

    from legal.cli import command_ir_train_transformer

    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 2026\n", encoding="utf-8")
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text("", encoding="utf-8")
    args = argparse.Namespace(
        config=str(config_path), override=[], pairs=str(pairs_path),
        output=str(tmp_path / "out"), seed=None, base_model=None, epochs=None,
        max_length=None, batch_size=None, gradient_accumulation=None,
        max_steps=None, max_train_samples=None, resume=None, save_steps=None,
        save_total_limit=None, no_best_checkpoint=None, pos_per_doc=None,
        upsample_multi=None, doc_level=None, doc_chunk_cap=None,
        gradient_checkpointing=None,
        pos_per_question=None, neg_hard_per_question=None,
        neg_random_per_question=None, learning_rate=None, eval_fraction=None,
        loss=None, warmup_ratio=None, weight_decay=None, lr_scheduler_type=None,
        logging_steps=None,
    )
    with pytest.raises(ValueError, match="rỗng"):
        command_ir_train_transformer(args)


def _pair(qid: str, label: int) -> dict:
    return {
        "question_id": qid,
        "label": label,
        "retrieval_score": 0.5,
        "query": f"câu hỏi {qid}",
        "passage": f"{qid}-{label}",
    }


def test_to_bce_rows_flat_pairs():
    out = _to_bce_rows([_pair("q1", 1), _pair("q1", 0)])
    assert out[0] == {"sentence_1": "câu hỏi q1", "sentence_2": "q1-1", "label": 1.0}
    assert all(set(r) == {"sentence_1", "sentence_2", "label"} for r in out)


def test_to_listwise_rows_groups_and_keeps_multi_pos():
    records = _to_listwise_rows([_pair("q1", 1), _pair("q2", 1), _pair("q2", 1), _pair("q2", 0)])
    assert len(records) == 2
    q2 = next(r for r in records if r["query"] == "câu hỏi q2")
    assert q2["labels"] == [1.0, 1.0, 0.0]  # multi-pos giữ nguyên
    assert len(q2["docs"]) == 3
    assert all(r["query"] for r in records)


def test_to_listwise_rows_skips_group_without_positive():
    records = _to_listwise_rows([_pair("q1", 0), _pair("q1", 0), _pair("q2", 1)])
    assert len(records) == 1
    assert records[0]["query"] == "câu hỏi q2"


def test_split_eval_deterministic_and_disjoint():
    rows = [_row(f"q{i}", 1, 0.5) for i in range(100)]
    train_rows, eval_rows = _split_eval(rows, eval_fraction=0.2, seed=2026)
    train_q = {r["question_id"] for r in train_rows}
    eval_q = {r["question_id"] for r in eval_rows}
    assert len(eval_q) == 20  # fraction 0.2 × 100 câu
    assert not (train_q & eval_q)
    assert train_q | eval_q == {f"q{i}" for i in range(100)}
    # Deterministic theo seed
    _, eval2 = _split_eval(rows, 0.2, 2026)
    assert {r["question_id"] for r in eval2} == eval_q
    # Fraction 0 → giữ nguyên
    all_train, no_eval = _split_eval(rows, 0.0, 2026)
    assert not no_eval and len(all_train) == 100


def test_best_checkpoint_bat_mac_dinh():
    assert TRAIN_DEFAULTS["best_checkpoint"] is True


def test_best_checkpoint_args_co_eval():
    args = _best_checkpoint_args(has_eval=True, enabled=True)
    assert args == {
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }


def test_best_checkpoint_args_tat_khi_opt_out():
    args = _best_checkpoint_args(has_eval=True, enabled=False)
    assert args == {"load_best_model_at_end": False}


def test_best_checkpoint_args_tat_khi_khong_eval():
    # Không eval split mà bật load_best là HF crash — phải tắt kể cả enabled.
    args = _best_checkpoint_args(has_eval=False, enabled=True)
    assert args == {"load_best_model_at_end": False}


def _docrow(qid, doc, label, score=0.5):
    return {
        "question_id": qid, "document_id": doc, "label": label,
        "retrieval_score": score,
    }


def test_pos_per_doc_mac_dinh_none_giu_hanh_vi_cu():
    assert TRAIN_DEFAULTS["pos_per_doc"] is None
    rows = [_docrow("q1", "d1", 1), _docrow("q1", "d1", 1), _docrow("q1", "d2", 0, 0.4)]
    kept = _cap_pairs_per_question(rows, None, None, None, None)
    assert kept == rows  # early-return, không đụng gì


def test_pos_per_doc_1_giu_best_chunk_moi_gold_doc():
    # Câu multi-gold: doc d2 (gold thứ 2) trước đây vô hình (cap_pos=1 cắt).
    rows = [
        _docrow("q1", "d1", 1, 0.9),
        _docrow("q1", "d1", 1, 0.2),  # chunk phụ cùng doc → cắt
        _docrow("q1", "d2", 1, 0.7),  # best chunk gold thứ 2 → GIỮ
        _docrow("q1", "d2", 1, 0.1),  # chunk phụ → cắt
        _docrow("q1", "d9", 0, 0.5),
    ]
    kept = _cap_pairs_per_question(rows, None, None, None, 1)
    assert [(r["document_id"], r["label"]) for r in kept] == [
        ("d1", 1), ("d2", 1), ("d9", 0),
    ]


def test_pos_per_doc_ket_hop_pos_per_question_cap_so_doc():
    rows = [
        _docrow("q1", "d1", 1, 0.9),
        _docrow("q1", "d2", 1, 0.7),
        _docrow("q1", "d9", 0, 0.5),
    ]
    kept = _cap_pairs_per_question(rows, 1, None, None, 1)
    assert [(r["document_id"], r["label"]) for r in kept] == [("d1", 1), ("d9", 0)]


def test_upsample_multi_tat_mac_dinh():
    assert TRAIN_DEFAULTS["upsample_multi"] is None
    rows = [_docrow("q1", "d1", 1), _docrow("q1", "d2", 1)]
    assert _upsample_multi_gold(rows, None) == rows
    assert _upsample_multi_gold(rows, 1) == rows


def test_upsample_multi_chi_lap_cau_multi_gold_doc():
    multi = [
        _docrow("qm", "d1", 1, 0.9),
        _docrow("qm", "d2", 1, 0.7),
        _docrow("qm", "d9", 0, 0.5),
    ]
    single = [_docrow("q1", "d1", 1, 0.9), _docrow("q1", "d9", 0, 0.5)]
    out = _upsample_multi_gold(multi + single, 4)
    # qm ×4 (cả pos lẫn neg — giữ tỉ lệ), q1 giữ nguyên
    assert len(out) == 3 * 4 + 2
    assert [r["question_id"] for r in out].count("qm") == 12
    assert [r["question_id"] for r in out].count("q1") == 2


def test_upsample_multi_nhieu_chunk_cung_doc_khong_tinh():
    # 2 pos cùng doc d1 = single-gold (không phải multi) → không lặp
    rows = [_docrow("q1", "d1", 1, 0.9), _docrow("q1", "d1", 1, 0.2)]
    assert _upsample_multi_gold(rows, 4) == rows


def test_upsample_multi_thieu_document_id_an_toan():
    rows = [
        {"question_id": "q1", "label": 1, "retrieval_score": 0.5},
        {"question_id": "q1", "label": 1, "retrieval_score": 0.4},
    ]
    assert _upsample_multi_gold(rows, 4) == rows  # không doc → coi single


def _chunkrow(qid, doc, label, passage):
    return {
        "question_id": qid, "document_id": doc, "label": label,
        "retrieval_score": 0.5, "query": f"câu hỏi {qid}", "passage": passage,
    }


def test_to_doc_rows_groups_chunks_and_doc_labels():
    rows = [
        _chunkrow("q1", "d1", 1, "gold-a"),
        _chunkrow("q1", "d1", 1, "gold-b"),  # chunk phụ cùng gold doc → cùng doc
        _chunkrow("q1", "d9", 0, "neg-a"),
        _chunkrow("q2", "d2", 1, "gold-c"),
    ]
    records = _to_doc_listwise_rows(rows)
    assert len(records) == 2
    q1 = next(r for r in records if r["query"] == "câu hỏi q1")
    assert q1["docs"] == [["gold-a", "gold-b"], ["neg-a"]]  # giữ thứ tự window
    assert q1["labels"] == [1.0, 0.0]  # label doc = max label chunk


def test_to_doc_rows_drops_group_without_gold():
    rows = [_chunkrow("q1", "d9", 0, "neg-a"), _chunkrow("q2", "d2", 1, "gold")]
    records = _to_doc_listwise_rows(rows)
    assert [r["query"] for r in records] == ["câu hỏi q2"]


def test_to_doc_rows_chunk_cap_and_missing_doc_id():
    rows = [
        _chunkrow("q1", "d1", 1, "a"),
        _chunkrow("q1", "d1", 1, "b"),
        _chunkrow("q1", "d1", 1, "c"),
        _chunkrow("q1", "d9", 0, "n"),
    ]
    assert _to_doc_listwise_rows(rows, chunk_cap=2)[0]["docs"][0] == ["a", "b"]
    assert _to_doc_listwise_rows(rows)[0]["docs"][0] == ["a", "b", "c"]  # None = giữ hết
    with pytest.raises(ValueError, match="chunk_cap"):
        _to_doc_listwise_rows(rows, chunk_cap=0)
    # Row thiếu document_id (test cũ) → mỗi row một doc, không gom, không crash
    nodoc = [
        {"question_id": "q1", "label": 1, "query": "câu hỏi q1", "passage": "x"},
        {"question_id": "q1", "label": 0, "query": "câu hỏi q1", "passage": "y"},
    ]
    rec = _to_doc_listwise_rows(nodoc)
    assert len(rec) == 1 and len(rec[0]["docs"]) == 2


def test_doc_level_defaults():
    assert TRAIN_DEFAULTS["doc_level"] is False
    assert TRAIN_DEFAULTS["doc_chunk_cap"] == 3


def test_train_rejects_doc_level_with_bce(tmp_path):
    pairs = tmp_path / "p.jsonl"
    pairs.write_text('{"question_id": "q1", "label": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="doc_level"):
        train_transformer_reranker(
            pairs, tmp_path / "o", seed=1, loss="bce", doc_level=True,
            eval_fraction=0.0,
        )


def test_train_rejects_doc_level_max_train_samples(tmp_path):
    pairs = tmp_path / "p.jsonl"
    pairs.write_text('{"question_id": "q1", "label": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="xé group"):
        train_transformer_reranker(
            pairs, tmp_path / "o", seed=1, loss="lambdaloss",
            doc_level=True, max_train_samples=10, eval_fraction=0.0,
        )


def _make_stub_model():
    """Stub CrossEncoder cho loss tests: điểm tra bảng theo text, có 1 tham
    số scale để kiểm chứng gradient chảy (stub thật không có param)."""
    torch = pytest.importorskip("torch")

    class _StubModel:
        num_labels = 1
        device = torch.device("cpu")

        def __init__(self, table):
            self._table = table
            self.p = torch.nn.Parameter(torch.tensor(1.0))

        def preprocess(self, pairs, prompt=None, task=None):
            return {"texts": [text for _, text in pairs]}

        def __call__(self, tokens):
            return {
                "scores": torch.stack(
                    [self._table[text] * self.p for text in tokens["texts"]]
                )
            }

    return torch, _StubModel


def test_st_lambda_version_pinned():
    st = pytest.importorskip("sentence_transformers")
    assert st.__version__ == ST_LAMBDA_PINNED  # upgrade ST → re-audit tail copy


def test_doc_lambda_parity_single_chunk():
    # Group 1-chunk/doc phải suy biến về đúng ST LambdaLoss (bitwise).
    torch, stub_cls = _make_stub_model()
    st_losses = pytest.importorskip("sentence_transformers.cross_encoder.losses")
    table = {"c1": torch.tensor(0.7), "c2": torch.tensor(0.2)}
    doc_loss = _doc_lambda_loss_class()(stub_cls(table))
    ref_loss = st_losses.LambdaLoss(stub_cls(table))
    labels = [torch.tensor([1.0, 0.0])]
    assert torch.equal(
        doc_loss((["q"], [[["c1"], ["c2"]]]), labels),
        ref_loss((["q"], [["c1", "c2"]]), labels),
    )


def test_doc_lambda_maxpool_selects_best_chunk():
    # Doc [c1=0.1, c2=0.9] phải cho đúng điểm như ST chấm c2 đơn (0.9).
    torch, stub_cls = _make_stub_model()
    st_losses = pytest.importorskip("sentence_transformers.cross_encoder.losses")
    table = {
        "c1": torch.tensor(0.1), "c2": torch.tensor(0.9), "c3": torch.tensor(0.3),
    }
    doc_loss = _doc_lambda_loss_class()(stub_cls(table))
    ref_loss = st_losses.LambdaLoss(stub_cls(table))
    labels = [torch.tensor([1.0, 0.0])]
    assert torch.equal(
        doc_loss((["q"], [[["c1", "c2"], ["c3"]]]), labels),
        ref_loss((["q"], [["c2", "c3"]]), labels),
    )


def test_doc_lambda_minibatch_invariant_and_backward():
    torch, stub_cls = _make_stub_model()
    cls = _doc_lambda_loss_class()
    table = {"c1": torch.tensor(0.4), "c2": torch.tensor(0.6), "c3": torch.tensor(0.2)}
    inputs = (["q"], [[["c1", "c2"], ["c3"]]])
    labels = [torch.tensor([1.0, 0.0])]
    loss_full = cls(stub_cls(table), mini_batch_size=32)(inputs, labels)
    stub = stub_cls(table)
    loss_micro = cls(stub, mini_batch_size=1)(inputs, labels)
    assert torch.equal(loss_full, loss_micro)
    loss_micro.backward()  # gradient phải chảy về tham số (qua max-pool)
    assert stub.p.grad is not None and torch.isfinite(stub.p.grad).all()

