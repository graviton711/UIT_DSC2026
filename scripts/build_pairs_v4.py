"""Sinh training_pairs_v4.jsonl cho micro-v4: pos 2 + hard 5 + random neg 1/câu.

Nguồn: artifacts/training_pairs.jsonl (mine gốc, 191,851 rows).
- Loại 500 câu dev (data/legalir/dev_500.json) — giữ protocol so sánh với v3-micro.
- Cap positives/hard negatives qua `_cap_pairs_per_question` (hard đã sort theo
  retrieval_score desc từ bản fix 2026-08-17).
- Random negatives trong file gốc BỊ HỎNG (bug best_chunk_texts cũ — passage là
  chunks của corpus[0..1]) → sinh MỚI 1 random neg/câu bằng best_chunk_texts
  với sparse.py đã fix, seed cố định để tái lập.

Chạy local CPU (~15-20 phút): uv run python scripts/build_pairs_v4.py
Output: artifacts/training_pairs_v4.jsonl + copy sang data/out/pairs-v4/.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from legal.indexing.sparse import LexicalRetriever
from legal.training.reranker import _cap_pairs_per_question
from legal.utils.config import load_config
from legal.utils.data import load_documents
from legal.utils.models import Document

SEED = 2026
POS_PER_QUESTION = 2
NEG_HARD_PER_QUESTION = 5
NEG_RANDOM_PER_QUESTION = 1


def main() -> None:
    config = load_config("configs/legacy_sparse.yaml", [])
    source_path = ROOT / "artifacts" / "training_pairs.jsonl"
    dev_path = ROOT / "data" / "legalir" / "dev_500.json"
    out_artifacts = ROOT / "artifacts" / "training_pairs_v4.jsonl"
    out_staging_dir = ROOT / "data" / "out" / "pairs-v4"

    dev_questions = json.loads(dev_path.read_text(encoding="utf-8"))
    dev_ids = set(dev_questions)

    rows_by_question: dict[str, list[dict]] = defaultdict(list)
    with source_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["question_id"] in dev_ids:
                continue
            rows_by_question[row["question_id"]].append(row)
    print(f"câu hỏi train (loại dev): {len(rows_by_question)}")

    kept = _cap_pairs_per_question(
        [row for rows in rows_by_question.values() for row in rows],
        pos_per_question=POS_PER_QUESTION,
        neg_hard_per_question=NEG_HARD_PER_QUESTION,
        neg_random_per_question=0,  # random cũ hỏng — sinh mới bên dưới
    )
    print(f"sau cap pos {POS_PER_QUESTION} + hard {NEG_HARD_PER_QUESTION}: {len(kept)}")

    documents: list[Document] = load_documents(
        ROOT / "data" / "legalir" / "selected_contexts"
    )
    documents_by_id = {document.document_id: document for document in documents}
    lexical = LexicalRetriever(config["retrieval"], cache_dir=ROOT / "artifacts" / "dense_cache")
    lexical.fit(documents)
    rng = np.random.default_rng(SEED)

    kept_by_question: dict[str, list[dict]] = defaultdict(list)
    for row in kept:
        kept_by_question[row["question_id"]].append(row)

    random_negatives: list[dict] = []
    all_ids = [document.document_id for document in documents]
    for index, (question_id, group) in enumerate(sorted(kept_by_question.items()), start=1):
        query = group[0]["query"]
        relevant = {
            row["document_id"]
            for row in rows_by_question[question_id]
            if int(row["label"])
        }
        used = {row["document_id"] for row in group} | relevant
        picked = str(all_ids[int(rng.integers(len(all_ids)))])
        while picked in used:
            picked = str(all_ids[int(rng.integers(len(all_ids)))])
        document = documents_by_id[picked]
        chunk_scores = lexical.score_chunks(query)
        passages = lexical.best_chunk_texts(query, [document], k=1, scores=chunk_scores)
        passage = passages[0][0] if passages and passages[0] else ""
        if not passage:
            continue
        random_negatives.append(
            {
                "question_id": question_id,
                "query": query,
                "document_id": document.document_id,
                "passage": passage,
                "label": 0,
                "retrieval_score": 0.0,
            }
        )
        if index % 1000 == 0:
            print(f"random negs: {index}/{len(kept_by_question)}")

    output_rows = kept + random_negatives
    labels = sum(1 for row in output_rows if int(row["label"]))
    print(
        f"pairs v4: {len(output_rows)} = {labels} pos + {len(output_rows) - labels} neg "
        f"(hard + {len(random_negatives)} random mới)"
    )
    steps = -(-len(output_rows) // 16)
    print(f"ước lượng steps (batch 16): {steps} — micro 1/3 lượt ≈ {-(-steps // 3)}")

    out_artifacts.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in output_rows) + "\n",
        encoding="utf-8",
    )
    out_staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_artifacts, out_staging_dir / out_artifacts.name)
    print(f"đã ghi {out_artifacts} và {out_staging_dir / out_artifacts.name}")


if __name__ == "__main__":
    main()
