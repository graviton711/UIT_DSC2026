# legal.generation

Lớp LLM answer của pipeline (chỉ chạy khi task = qa).

| File | Trách nhiệm |
|---|---|
| `pipeline.py` | `QAExample`/`Evidence`, `load_qa_examples`, `EvidenceRetriever` (`HybridRanker` + `best_passage`), `LegalQAPipeline` |
| `answer.py` | `NearestAnswerMemory`, `ExtractiveAnswerGenerator`, `TransformersAnswerGenerator` |
| `evaluation.py` | `meteor_score`, `rouge_l_score`, `evaluate_answers`, `load_submission_answers` |
| `submission.py` | `answers_to_submission`, `create_submission_files`, `validate_submission` |

Input: top-k `RankedDocument` (từ `legal.retrieval`) → Output: answer string /
QA submission.

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`, `legal.retrieval`, `legal.prompts`.
