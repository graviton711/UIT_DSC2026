"""Retrieve hybrid (sparse+dense RRF) top-40 docs × top-5 chunks/câu — GPU step.

Chạy trên KERNEL GPU T4 (step `retrieve-candidates`):
    python scripts/retrieve_candidates.py --config configs/production.yaml --parallel 2

--parallel N: shard câu hỏi questions[i::N], mỗi shard 1 GPU, parent gộp
interleave về đúng thứ tự (deterministic-identical với single). Trong mỗi
shard (và single): batch dense-encode N queries/lần (`--query-batch`, mặc định
64) rồi mới search/pool từng câu — GPU đỡ chạy batch_size=1.

Cửa sổ candidate = cửa sổ serve của pipeline (ranking.py): RRF fuse
sparse (word+char+reference+metadata, chunk→doc max-pool) và dense ở
tầng DOC → top `reranker.candidate_k` doc → mỗi doc top `reranker.chunk_k`
chunk theo sparse (chunk_selection mặc định sparse) → zero-shot reranker
chấm từng chunk rồi MaxP về doc. Đúng phân phối serve để mine biết
điểm yếu reranker.

Đọc từ config:
    data.train_questions   — câu hỏi cần retrieve
    reranker.candidate_k   — số DOC top-K (mặc định 40, = window serve)
    reranker.chunk_k       — số chunk/doc (mặc định 5, = chunk_k serve)

Output:
    artifacts/candidates_top40.jsonl — per question:
      - docs: doc-window scores doc-level (combined/lexical/dense/reference/
        metadata) — đủ để tầng sau (eval/LTR) xếp lại mà không fit lại pipeline
      - candidates: 40 doc × chunk_k chunk với chunk_index, chunk_text,
        sparse_score, document_id, doc_rank, chunk_rank_in_doc
    + Recall@K doc-window logged (đúng candidate set, không phải pool toàn corpus)
    + sidecar candidates_top40.meta.json — fingerprint (chunk_selection,
      chunk_k, candidate_k, dense model/fusion) để eval fail loud khi file
      build bằng config khác (vụ đo số rác im lặng trước fix chunk_selection).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.pipeline import RetrievalPipeline
from legal.retrieval.ranking import candidates_fingerprint
from legal.utils.config import load_config, project_path
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging


def window_metrics(rankings, gold_sets, cutoffs=(40, 5)):
    """Recall doc-window theo 2 công thức (fix 18/09: tên cũ `Recall@K` là
    hit-rate, đem trừ với mean-recall của eval là sai số học).

    rankings: dict qid → list document_id theo thứ tự rank.
    gold_sets: dict qid → set document_id gold.
    Trả dict cutoff → {"recall": mean-recall đúng chuẩn BTC
    (|gold∩window|/|gold| trung bình), "hit_rate": hit-rate chẩn đoán
    (tỉ lệ câu có ≥1 gold trong window), "n": số câu có gold}.
    Câu không gold → bỏ qua (khớp guard cũ; train/dev hiện không có câu này).
    """
    result = {}
    for cutoff in cutoffs:
        recalls = []
        hits = 0
        for qid, ranked in rankings.items():
            gold = gold_sets.get(qid) or set()
            if not gold:
                continue
            inter = len(gold & set(ranked[:cutoff]))
            recalls.append(inter / len(gold))
            hits += 1 if inter else 0
        n = len(recalls)
        result[cutoff] = {
            "recall": sum(recalls) / n if n else 0.0,
            "hit_rate": hits / n if n else 0.0,
            "n": n,
        }
    return result


def _retrieve_one(question, pipeline, lexical, by_id, doc_k, chunk_k, dense_vec=None):
    """Retrieve 1 câu → (record candidates, ranked ids top-window).

    dense_vec: điểm dense doc-level tính sẵn (score_all_batch) — None thì rank
    tự tính lẻ (đường cũ, giữ nguyên hành vi).
    Chunk selection mirror serve: đọc `reranker.chunk_selection` (sparse|dense)
    — fix 19/09: trước đây hard-code sparse, eval/mine mirror lệch serve thật.
    """
    """Retrieve 1 câu → (record candidates, ranked ids top-window).

    dense_vec: điểm dense doc-level tính sẵn (score_all_batch) — None thì rank
    tự tính lẻ (đường cũ, giữ nguyên hành vi).
    Chunk selection mirror serve: đọc `reranker.chunk_selection` (sparse|dense)
    — fix 19/09: trước đây hard-code sparse, eval/mine mirror lệch serve thật.
    """
    hybrid = pipeline.hybrid
    ranked = pipeline.rank(question.text, dense_vec)
    window_docs = ranked[:doc_k]
    chunk_selection = str(
        (hybrid.reranker_config or {}).get("chunk_selection", "sparse")
    )
    chunk_scores = lexical.score_chunks(question.text)
    if chunk_selection == "dense":
        if hybrid.dense is None:
            raise ValueError("chunk_selection=dense cần retrieval.dense.enabled=true")
        if len(hybrid.dense.embeddings) != len(lexical.chunks):
            raise RuntimeError(
                f"dense chunks ({len(hybrid.dense.embeddings)}) != lexical "
                f"chunks ({len(lexical.chunks)}) — chunk_selection=dense chỉ đúng khi "
                "dense thừa kế chunking lexical (bỏ dense.chunking)"
            )
        chunk_scores = np.asarray(
            hybrid.dense.chunk_scores(question.text), dtype=np.float32
        )
    ordered_docs = [by_id[row.document_id] for row in window_docs]
    groups = lexical.best_chunk_indices(question.text, ordered_docs, k=chunk_k, scores=chunk_scores)
    docs = [
        {
            "document_id": row.document_id,
            "doc_rank": position,
            "combined": float(row.score),
            "lexical_score": float(row.lexical_score),
            "dense_score": float(row.dense_score),
            "reference_score": float(row.reference_score),
            "metadata_score": float(row.metadata_score),
        }
        for position, row in enumerate(window_docs, start=1)
    ]
    candidates: list[dict] = []
    doc_rank = 0
    for row, indices in zip(window_docs, groups):
        doc_rank += 1
        if not indices:
            continue
        for chunk_rank_in_doc, ci in enumerate(indices, start=1):
            candidates.append({
                "chunk_index": int(ci),
                "chunk_text": f"{lexical.chunks[int(ci)].title}\n{lexical.chunks[int(ci)].content}".strip(),
                "sparse_score": float(chunk_scores[int(ci)]),
                "document_id": row.document_id,
                "doc_rank": doc_rank,
                "chunk_rank_in_doc": chunk_rank_in_doc,
                "rank": len(candidates) + 1,  # compat: rank tổng
            })
    record = {
        "question_id": question.question_id,
        "query": question.text,
        "docs": docs,
        "candidates": candidates,
    }
    ranked_ids = [row.document_id for row in window_docs]
    return record, ranked_ids


def _report_metrics(rankings_all, relevant_sets, cutoffs, dev_ids, logger, tag=""):
    """Log window_hit_rate/window_recall toàn tập + lát cắt dev (dùng chung
    single và parent-merge)."""
    metrics = window_metrics(rankings_all, relevant_sets, cutoffs)
    for cutoff in cutoffs:
        row = metrics[cutoff]
        logger.info(
            "%swindow_hit_rate@%d (hybrid doc-window): %d/%d = %.1f%%",
            tag, cutoff, round(row["hit_rate"] * row["n"]), row["n"], 100.0 * row["hit_rate"],
        )
        logger.info(
            "%swindow_recall@%d (mean-recall đúng chuẩn BTC): %.4f (%d câu)",
            tag, cutoff, row["recall"], row["n"],
        )
    if dev_ids:
        dev_rankings = {qid: ids for qid, ids in rankings_all.items() if qid in dev_ids}
        if dev_rankings:
            dev_metrics = window_metrics(dev_rankings, relevant_sets, cutoffs)
            for cutoff in cutoffs:
                row = dev_metrics[cutoff]
                logger.info(
                    "%swindow_recall@%d (dev %d câu): %.4f | hit_rate: %.1f%%",
                    tag, cutoff, row["n"], row["recall"], 100.0 * row["hit_rate"],
                )


def _write_record(handle, record) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_candidates_meta(out_path, config, logger, n_questions: int) -> None:
    meta_path = Path(str(out_path)).with_suffix(".meta.json")
    payload = {**candidates_fingerprint(config), "n_questions": n_questions}
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Đã ghi fingerprint %s", meta_path)


def _save_qembs(path, question_ids, matrix, model_name, logger) -> None:
    """Lưu ma trận query embeddings cho mine tái dùng (khỏi encode lại ~1000s CPU).

    Mine khớp theo question_id + model, lệch là fallback encode như cũ.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        np.savez_compressed(
            handle,
            ids=np.asarray(list(question_ids)),
            embeddings=np.asarray(matrix, dtype=np.float32),
            model=np.asarray(str(model_name)),
        )
    logger.info("Đã lưu query embeddings %s (%d queries)", path.name, len(question_ids))


def _save_shard_qembs(args, questions, pipeline, query_batch, out_path, logger) -> None:
    """Shard lưu qembs part của mình — parent gộp theo interleave."""
    if pipeline.hybrid.dense is None:
        return
    qmat = pipeline.hybrid.dense._query_matrix([q.text for q in questions], query_batch)
    part = Path(str(out_path)).with_name(f"qembs_part{args.shard_index}.npz")
    _save_qembs(
        part,
        [q.question_id for q in questions],
        qmat,
        pipeline.hybrid.dense.config.get("model", ""),
        logger,
    )


def _merge_qemb_parts(parts, out_path, logger) -> int:
    """Gộp qembs part các shards theo đúng interleave round-robin của records
    (shard s giữ questions[s::N]) → ma trận đúng thứ tự câu gốc."""
    payloads = []
    for part in parts:
        if not Path(part).is_file():
            logger.warning("Thiếu qembs part %s — bỏ merge qembs", part)
            return 0
        with np.load(part, allow_pickle=False) as data:
            payloads.append((
                [str(x) for x in data["ids"]],
                np.asarray(data["embeddings"], dtype=np.float32),
                str(data["model"]),
            ))
    if len({model for _, _, model in payloads}) != 1:
        logger.warning("qembs parts khác model — bỏ merge")
        return 0
    ordered_ids: list[str] = []
    rows = []
    longest = max(len(ids) for ids, _, _ in payloads)
    for r in range(longest):
        for ids, mat, _ in payloads:
            if r < len(ids):
                ordered_ids.append(ids[r])
                rows.append(mat[r])
    _save_qembs(out_path, ordered_ids, np.stack(rows), payloads[0][2], logger)
    for part in parts:
        try:
            Path(part).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Không xóa được %s (%s)", part, exc)
    return len(ordered_ids)


def _merge_parts_to_file(parts, out_path) -> int:
    """Gộp part JSONL các shards, interleave round-robin về đúng thứ tự câu gốc
    (shard s giữ questions[s::N]). Stream từng dòng — KHÔNG giữ records trong
    RAM (fix 18/09: dumps 1 string 3500 records ~GBs là điểm OOM -9). Trả số dòng.
    """
    from contextlib import ExitStack

    merged = 0
    with ExitStack() as stack:
        streams = [stack.enter_context(open(part, encoding="utf-8")) for part in parts]
        with out_path.open("w", encoding="utf-8") as out:
            alive = [True] * len(streams)
            while any(alive):
                for index, handle in enumerate(streams):
                    if not alive[index]:
                        continue
                    line = handle.readline()
                    if line == "":
                        alive[index] = False
                        continue
                    if line.strip():
                        out.write(line if line.endswith("\n") else line + "\n")
                        merged += 1
    return merged


def _cleanup_parts(parts, logger) -> None:
    """Xóa part files sau merge xong (trung gian, không phải sản phẩm — để lại
    là tốn GBs disk + lọt vào collect_outputs)."""
    for part in parts:
        try:
            Path(part).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Không xóa được part file %s (%s)", part, exc)


def _read_rankings(path) -> dict[str, list[str]]:
    """Đọc JSONL candidates → {qid: [doc ids theo thứ tự docs]} (nhẹ, chỉ ids)."""
    rankings: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rec = json.loads(line)
                rankings[rec["question_id"]] = [d["document_id"] for d in rec.get("docs", [])]
    return rankings


def _run_sharded_parent(args) -> None:
    """Parent: spawn N shard (mỗi shard 1 GPU qua CUDA_VISIBLE_DEVICES), gộp
    interleave về đúng thứ tự, tính metrics 1 lần trên full set."""
    import os
    import subprocess
    import sys

    setup_logging()
    logger = get_logger("retrieve-candidates")
    parts = [ROOT / f"artifacts/candidates_part{index}.jsonl" for index in range(args.parallel)]
    base = [sys.executable, str(Path(__file__)), "--config", args.config,
            "--out", args.out]
    if args.query_batch is not None:
        base += ["--query-batch", str(args.query_batch)]
    if args.override:
        base += ["--override", *args.override]
    procs = []
    for index in range(args.parallel):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(index)
        cmd = [*base, "--shard-index", str(index), "--shard-count", str(args.parallel),
               "--part-out", str(parts[index])]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [proc.wait() for proc in procs]
    if any(codes):
        raise SystemExit(f"Shard thất bại, exit codes: {codes}")
    for part in parts:
        if not part.exists():
            raise SystemExit(f"Thiếu part file {part} — shard chưa ghi xong")

    config = load_config(ROOT / args.config, args.override)
    questions_path = config.get("data", {}).get("train_questions", "data/legalir/train.json")
    questions = load_questions(project_path(config, questions_path), require_labels=True)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Gộp stream + validate đủ câu (shard crash giữa chừng → thiếu dòng → fail loud).
    merged = _merge_parts_to_file(parts, out_path)
    if merged != len(questions):
        raise SystemExit(f"Gộp thiếu: {merged}/{len(questions)} records (shard ghi dở?)")
    _cleanup_parts(parts, logger)
    logger.info("Đã gộp %d shards → %d questions → %s", args.parallel, merged, out_path)
    _write_candidates_meta(out_path, config, logger, merged)
    qemb_parts = [
        Path(str(part)).with_name(
            Path(str(part)).name.replace("candidates_part", "qembs_part").replace(".jsonl", ".npz")
        )
        for part in parts
    ]
    _merge_qemb_parts(qemb_parts, out_path.parent / "qembs_train.npz", logger)
    relevant_sets = {q.question_id: set(q.positive_document_ids) for q in questions}
    rankings_all = _read_rankings(out_path)
    doc_k = int(config.get("reranker", {}).get("candidate_k", 40))
    dev_ids = _dev_ids(config, logger)
    _report_metrics(rankings_all, relevant_sets, (doc_k, 5), dev_ids, logger)


def _dev_ids(config, logger) -> set:
    dev_path = (config.get("data", {}) or {}).get("dev_questions")
    if not dev_path:
        return set()
    try:
        return {q.question_id for q in load_questions(project_path(config, dev_path))}
    except Exception as exc:  # noqa: BLE001 — thiếu file dev: bỏ slice, không chặn mine
        logger.warning("Không đọc được dev_questions (%s) — bỏ lát cắt dev", exc)
        return set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--out", default="artifacts/candidates_top40.jsonl")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--parallel", type=int, default=1,
                        help=">1: spawn N shard, mỗi shard 1 GPU (như eval --parallel)")
    parser.add_argument("--shard-index", type=int, default=0, help="(Nội bộ) Chỉ số shard hiện tại")
    parser.add_argument("--shard-count", type=int, default=1, help="(Nội bộ) Tổng số shard")
    parser.add_argument("--part-out", help="(Nội bộ) Shard ghi records partial JSON rồi thoát")
    parser.add_argument("--query-batch", type=int, default=None,
                        help="Encode dense N queries/lần (mặc định retrieval.dense.query_batch_size hoặc 64)")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("retrieve-candidates")

    if args.parallel > 1 and args.shard_count == 1:
        _run_sharded_parent(args)
        return

    config = load_config(ROOT / args.config, args.override)

    # Ép reranker=none (giữ dense để đo hybrid) — chỉ đo retrieval thô.
    config.setdefault("reranker", {})["type"] = "none"

    # Window = đúng window serve
    doc_k = int(config.get("reranker", {}).get("candidate_k", 40))
    chunk_k = int(config.get("reranker", {}).get("chunk_k", 5))
    if doc_k < 1:
        doc_k = 40
    if chunk_k < 1:
        chunk_k = 5

    questions_path = config.get("data", {}).get("train_questions", "data/legalir/train.json")

    logger.info("Load documents...")
    documents = load_documents(project_path(config, config["data"]["documents"]))
    logger.info("Đã đọc %d documents", len(documents))
    questions = load_questions(project_path(config, questions_path), require_labels=True)
    logger.info("Đã đọc %d questions từ %s", len(questions), questions_path)
    relevant_sets = {q.question_id: set(q.positive_document_ids) for q in questions}

    if args.shard_count > 1:
        questions = questions[args.shard_index :: args.shard_count]
        logger.info(
            "Shard %d/%d — %d câu", args.shard_index + 1, args.shard_count, len(questions)
        )
    tag = f"shard {args.shard_index + 1}/{args.shard_count} " if args.shard_count > 1 else ""

    logger.info("Fit retrieval (lexical + dense) — cùng code path serve...")
    pipeline = RetrievalPipeline(config, documents)
    lexical = pipeline.hybrid.lexical
    by_id = {d.document_id: d for d in documents}

    dense_cfg = (config.get("retrieval", {}) or {}).get("dense", {}) or {}
    query_batch = args.query_batch or int(dense_cfg.get("query_batch_size", 64))
    use_dense_batch = pipeline.hybrid.dense is not None and query_batch > 1
    logger.info(
        "Dense batch cross-question: %s (query_batch=%d)",
        "BẬT" if use_dense_batch else "tắt (lẻ từng câu)", query_batch,
    )

    sharded = args.shard_count > 1
    if sharded:
        out_path = Path(args.part_out) if args.part_out else ROOT / f"artifacts/candidates_part{args.shard_index}.jsonl"
    else:
        out_path = ROOT / args.out
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Ghi stream từng record (không accumulate GBs trong RAM — fix OOM -9 18/09:
    # dumps 1 string 3500 records là spike đúng lúc RAM cạn).
    # Shard chỉ ghi file; single giữ thêm top doc_k ids cho metrics.
    rankings_all: dict[str, list[str]] = {}
    started = time.perf_counter()
    done = 0

    with out_path.open("w", encoding="utf-8") as out_file:
        for bstart in range(0, len(questions), query_batch):
            chunk_qs = questions[bstart : bstart + query_batch]
            if use_dense_batch:
                dense_vecs = pipeline.hybrid.dense.score_all_batch(
                    [q.text for q in chunk_qs], doc_k, batch_size=query_batch
                )
            else:
                dense_vecs = [None] * len(chunk_qs)
            for question, dense_vec in zip(chunk_qs, dense_vecs):
                record, ranked_ids = _retrieve_one(
                    question, pipeline, lexical, by_id, doc_k, chunk_k, dense_vec
                )
                _write_record(out_file, record)
                if not sharded:
                    rankings_all[question.question_id] = ranked_ids
                done += 1
                if done % 500 == 0 or done == len(questions):
                    elapsed = time.perf_counter() - started
                    per = elapsed / done if done else 0.0
                    logger.info(
                        "%sretrieve: %d/%d (%.2fs/câu, còn ~%.1f phút)",
                        tag, done, len(questions), per, per * (len(questions) - done) / 60,
                    )

    if sharded:
        logger.info(
            "Shard %d/%d đã ghi %s (%d câu)",
            args.shard_index + 1, args.shard_count, out_path, done,
        )
        _save_shard_qembs(args, questions, pipeline, query_batch, out_path, logger)
        return

    cutoffs = (doc_k, 5)
    _report_metrics(rankings_all, relevant_sets, cutoffs, _dev_ids(config, logger), logger)
    logger.info(
        "Candidates/câu: ~%d (doc_k=%d × chunk_k=%d)",
        doc_k * chunk_k, doc_k, chunk_k,
    )
    logger.info("Đã ghi %d questions → %s", done, out_path)
    _write_candidates_meta(out_path, config, logger, done)
    if pipeline.hybrid.dense is not None:
        # Encode thêm 1 lượt để lưu qembs tái dùng cho mine (~vài phút GPU,
        # rẻ hơn 1000s CPU encode lại; không đụng scores đã ghi).
        logger.info("Encode query embeddings để lưu tái dùng...")
        qmat = pipeline.hybrid.dense._query_matrix(
            [q.text for q in questions], query_batch
        )
        _save_qembs(
            out_path.parent / "qembs_train.npz",
            [q.question_id for q in questions],
            qmat,
            pipeline.hybrid.dense.config.get("model", ""),
            logger,
        )


if __name__ == "__main__":
    main()
