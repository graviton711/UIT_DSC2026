# legal.retrieval

Retrieve + rerank — engine rank chung cho cả hai task.

| File | Trách nhiệm |
|---|---|
| `ranking.py` | `HybridRanker` — blend lexical + dense + reference + metadata; reranker qua DI; offset bảo toàn thứ tự candidate |
| `rerank.py` | `pair_features` (10 đặc trưng) + `FEATURE_NAMES`, `FeatureReranker`, `TransformerReranker`, `build_reranker` |
| `pipeline.py` | `RetrievalPipeline` — facade IR: HybridRanker + cache_dir/reranker từ config |
| `evaluation.py` | `evaluate_rankings` — Recall/Precision top_k 1-5 (metric IR) |
| `submission.py` | `rankings_to_submission`, `create_submission_files`, `validate_submission` (3-5 doc/câu) |

IR dừng tại đây (đóng submission). QA tiếp tục sang `legal.generation`.

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`.
