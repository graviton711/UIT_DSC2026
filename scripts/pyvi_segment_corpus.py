"""Pyvi word-segmentation toàn corpus + eval sparse recall dev 500 (paired).

Step `pyvi-tokenize` (CPU kernel, mounts data + out-lexical):
    python scripts/pyvi_segment_corpus.py [--max-questions 3] [--limit-chunks 2000]

1. `pip install pyvi` (runtime, im lặng nếu đã có).
2. Segment toàn bộ chunk texts (title + content) bằng `ViTokenizer` —
   multiprocessing Pool, chunksize lớn; ghi `artifacts/pyvi_segments.jsonl`
   (atomically) → step tự push dataset `out-pyvi` — mount vào mọi kernel sau,
   không tokenize lại bao giờ.
3. Eval PAIRED trên dev 500 (sparse-only, fusion production 0.55/0.35/0.10/0.10):
   - baseline = word matrix REGEX từ lexical cache (validate phải ra 0.9517 @40)
   - pyvi     = word TF-IDF fit trên segmented text (ngram 1-2, cap 250K —
                cùng mọi tham số, chỉ đổi tokenizer)
   - char channel GIỮ NGUYÊN từ cache → cô lập đúng biến tokenizer.
4. Bảng paired in log + dump `artifacts/pyvi_recall.json`.

Gate integrate: pyvi @40 > baseline @40 (paired, cùng dev 500).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.indexing.sparse import LexicalRetriever, _chunk_texts  # noqa: E402
from legal.utils.config import load_config, project_path  # noqa: E402
from legal.utils.data import load_documents, load_questions  # noqa: E402
from legal.utils.io import write_atomic  # noqa: E402
from legal.utils.logging import get_logger, setup_logging  # noqa: E402

CUTOFFS = (5, 10, 20, 30, 40, 50, 60, 80, 100)

_TOKENIZER = None


def _init_worker() -> None:
    global _TOKENIZER
    from pyvi import ViTokenizer

    _TOKENIZER = ViTokenizer


def _seg(text: str) -> str:
    return _TOKENIZER.tokenize(text)


DOC_NUMBER_REJOIN_RE = re.compile(
    r"(\d+(?:\s/\s\d+)*)\s/\s([A-Za-zÀ-ỹĐđ0-9]+(?:\s-\s[A-Za-zÀ-ỹĐđ0-9]+)*)"
)


def _rejoin_doc_numbers(text: str) -> str:
    """Pyvi tách vỡ số hiệu văn bản: `75/2017/NĐ-CP` → `75 / 2017 / NĐ - CP`.

    Re-join về `75/2017/NĐ-CP` — giữ exact-match token như tokenizer regex
    baseline (reference channel chỉ đền bù 0.10 weight, không đủ).
    """
    return DOC_NUMBER_REJOIN_RE.sub(
        lambda m: m.group(1).replace(" ", "") + "/" + m.group(2).replace(" ", ""), text
    )


def _pyvi_tokens(segmented: str) -> list[str]:
    return _rejoin_doc_numbers(segmented).split()


def _seg_and_tokens(text: str) -> str:
    """Query side: segment rồi rejoin số hiệu — trả text, vectorizer tự split."""
    return _rejoin_doc_numbers(_seg(text))


def ensure_pyvi(logger) -> None:
    global _TOKENIZER
    try:
        import pyvi  # noqa: F401

        logger.info("pyvi đã có sẵn")
    except ImportError:
        logger.info("Cài pyvi...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "pyvi"], check=True
        )
    from pyvi import ViTokenizer

    _TOKENIZER = ViTokenizer
    logger.info("pyvi sẵn sàng (main process)")


def evaluate_stream(
    word_matrix,
    word_vectorizer,
    questions,
    base,
    n_docs,
    doc_ids,
    weights,
    logger,
    label: str,
    query_transform=None,
) -> tuple[dict[int, list[float]], dict[int, int]]:
    """Chấm sparse-only cho 1 word channel (word+char+refs+meta, max-pool)."""
    char_matrix = base.char_matrix.tocsc()
    char_vectorizer = base.char_vectorizer
    chunk_doc = base.chunk_document_indices
    recalls = {c: [] for c in CUTOFFS}
    misses = {c: 0 for c in CUTOFFS}
    max_cut = max(CUTOFFS)
    started = time.perf_counter()
    for qi, question in enumerate(questions, start=1):
        text = question.text if query_transform is None else query_transform(question.text)
        wq = word_vectorizer.transform([text]).T.tocsc()
        word_scores = np.asarray((word_matrix @ wq).toarray()).reshape(-1)
        cq = char_vectorizer.transform([normalize_query(question.text)]).T.tocsc()
        char_scores = np.asarray((char_matrix @ cq).toarray()).reshape(-1)
        wp = np.zeros(n_docs, dtype=np.float32)
        np.maximum.at(wp, chunk_doc, word_scores)
        cp = np.zeros(n_docs, dtype=np.float32)
        np.maximum.at(cp, chunk_doc, char_scores)
        refs = _reference_scores(question.text, base.reference_index, n_docs)
        meta = _metadata_scores_from_index(question.text, base.metadata_index, base.metadata_active)
        combined = weights["word"] * minmax(wp) + weights["char"] * minmax(cp) + weights["ref"] * refs + weights["meta"] * meta
        order = np.argsort(-combined, kind="stable")[:max_cut]
        ranked = {doc_ids[i] for i in order}
        rel = set(question.positive_document_ids)
        for c in CUTOFFS:
            overlap = len(rel & set(list(ranked)[:c]))
            recalls[c].append(overlap / len(rel))
            if overlap < len(rel):
                misses[c] += 1
        if qi % 100 == 0 or qi == len(questions):
            per = (time.perf_counter() - started) / qi
            logger.info("[%s] %d/%d (tb %.2fs/câu)", label, qi, len(questions), per)
    return recalls, misses


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    low = float(values.min(initial=0.0))
    high = float(values.max(initial=0.0))
    if high - low < 1e-8:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def normalize_query(text: str) -> str:
    from legal.utils.text import normalize_text

    return normalize_text(text)


def _reference_scores(query, reference_index, num_documents):
    from legal.indexing.sparse import _reference_scores as fn

    return fn(query, reference_index, num_documents)


def _metadata_scores_from_index(query, metadata_index, metadata_active):
    from legal.indexing.sparse import _metadata_scores_from_index as fn

    return fn(query, metadata_index, metadata_active)


def rows_from(recalls: dict[int, list[float]]) -> dict[str, float]:
    return {f"recall@{c}": round(float(np.mean(v)), 4) for c, v in recalls.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ir_competitive.yaml")
    parser.add_argument("--questions", default="data/legalir/dev_500.json")
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--limit-chunks", type=int, default=None, help="Smoke: chỉ segment N chunk đầu (kết quả recall KHÔNG hợp lệ)")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--out-jsonl", default="artifacts/pyvi_segments.jsonl")
    parser.add_argument("--out-results", default="artifacts/pyvi_recall.json")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("pyvi-tokenize")
    ensure_pyvi(logger)

    from sklearn.feature_extraction.text import TfidfVectorizer

    config = load_config(ROOT / args.config, [])
    retrieval_config = config["retrieval"]
    weights = {
        "word": float(retrieval_config.get("word_weight", 0.55)),
        "char": float(retrieval_config.get("char_weight", 0.35)),
        "ref": float(retrieval_config.get("reference_weight", 0.10)),
        "meta": float(retrieval_config.get("metadata_weight", 0.10)),
    }

    logger.info("Load documents...")
    documents = load_documents(project_path(config, config["data"]["documents"]))
    questions = load_questions(project_path(config, args.questions), require_labels=True)
    if args.max_questions:
        questions = questions[: args.max_questions]

    logger.info("Nạp lexical base (cache hit — word regex + char + refs + meta)...")
    base = LexicalRetriever(
        retrieval_config, cache_dir=ROOT / "artifacts" / "dense_cache"
    ).fit(documents)
    chunks = base.chunks
    chunk_texts = _chunk_texts(chunks)
    n_docs = len(documents)
    doc_ids = [d.document_id for d in documents]
    logger.info("Chunks: %d, docs: %d", len(chunk_texts), n_docs)

    # 1) Segment toàn corpus — multiprocessing
    texts = chunk_texts if args.limit_chunks is None else chunk_texts[: args.limit_chunks]
    logger.info("Segment %d chunks bằng pyvi (%d procs)...", len(texts), args.processes)
    from multiprocessing import Pool

    segmented: list[str] = []
    started = time.perf_counter()
    with Pool(args.processes, initializer=_init_worker) as pool:
        for index, seg in enumerate(pool.imap(_seg, texts, chunksize=500), start=1):
            segmented.append(seg)
            if index % 10_000 == 0 or index == len(texts):
                done_chars = sum(len(t) for t in texts[:index])
                rate = done_chars / (time.perf_counter() - started)
                eta_min = (sum(len(t) for t in texts) - done_chars) / rate / 60 if rate > 0 else 0.0
                logger.info(
                    "segment: %d/%d (%.0fK chars/s, còn ~%.0f phút)",
                    index, len(texts), rate / 1000, eta_min,
                )
    logger.info("Segment xong %.1fs", time.perf_counter() - started)

    # 2) Ghi dataset jsonl (atomically)
    out_jsonl = ROOT / args.out_jsonl
    lines = []
    for chunk, seg in zip(chunks if args.limit_chunks is None else chunks[: args.limit_chunks], segmented):
        lines.append(json.dumps({"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id, "segmented": seg}, ensure_ascii=False))
    write_atomic(
        out_jsonl,
        lambda path: path.write_text("".join(line + "\n" for line in lines), encoding="utf-8"),
    )
    logger.info("Đã ghi %s (%d dòng)", out_jsonl, len(lines))

    if args.limit_chunks is not None:
        logger.warning("Smoke mode (limit-chunks) — bỏ qua eval, kết quả KHÔNG hợp lệ")
        return

    # 3) Fit word TF-IDF trên segmented (cùng tham số, chỉ đổi tokenizer)
    logger.info("Fit word TF-IDF pyvi (%d segmented texts)...", len(segmented))
    t0 = time.perf_counter()
    pyvi_vectorizer = TfidfVectorizer(
        tokenizer=_pyvi_tokens,
        token_pattern=None,
        lowercase=False,
        ngram_range=tuple(retrieval_config.get("word_ngram_range", [1, 2])),
        sublinear_tf=True,
        max_features=int(retrieval_config.get("max_word_features", 250_000)),
        min_df=1,
        dtype=np.float32,
    )
    pyvi_matrix = pyvi_vectorizer.fit_transform(segmented).tocsc()
    logger.info(
        "Pyvi word matrix %s, %d features, fit %.1fs",
        pyvi_matrix.shape, len(pyvi_vectorizer.get_feature_names_out()), time.perf_counter() - t0,
    )

    # 4) Eval paired
    logger.info("Eval baseline (word regex từ cache)...")
    baseline_recalls, baseline_misses = evaluate_stream(
        base.word_matrix, base.word_vectorizer, questions, base, n_docs, doc_ids, weights, logger, "baseline"
    )
    logger.info("Eval pyvi...")
    pyvi_recalls, pyvi_misses = evaluate_stream(
        pyvi_matrix, pyvi_vectorizer, questions, base, n_docs, doc_ids, weights, logger, "pyvi",
        query_transform=_seg_and_tokens,
    )

    b_rows, p_rows = rows_from(baseline_recalls), rows_from(pyvi_recalls)
    header = f"{'luồng':10s} " + " ".join(f"@{c:<7d}" for c in CUTOFFS)
    print("\n" + header)
    print("-" * len(header))
    print(f"{'baseline':10s} " + " ".join(f"{b_rows[f'recall@{c}']:.4f}  " for c in CUTOFFS))
    print(f"{'pyvi':10s} " + " ".join(f"{p_rows[f'recall@{c}']:.4f}  " for c in CUTOFFS))
    print(f"{'delta':10s} " + " ".join(
        f"{p_rows[f'recall@{c}'] - b_rows[f'recall@{c}']:+.4f} " for c in CUTOFFS
    ))

    out_results = ROOT / args.out_results
    out_results.parent.mkdir(parents=True, exist_ok=True)
    out_results.write_text(
        json.dumps(
            {
                "cutoffs": list(CUTOFFS),
                "questions": len(questions),
                "baseline": rows_from(baseline_recalls),
                "pyvi": rows_from(pyvi_recalls),
                "baseline_miss": {str(c): baseline_misses[c] for c in CUTOFFS},
                "pyvi_miss": {str(c): pyvi_misses[c] for c in CUTOFFS},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Đã ghi %s", out_results)


if __name__ == "__main__":
    main()
