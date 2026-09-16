# legal.generation

Lớp LLM answer của pipeline (chỉ chạy khi task = qa).

| File | Trách nhiệm |
|---|---|
| `pipeline.py` | `QAExample`/`Evidence`, `load_qa_examples`, `EvidenceRetriever` (`HybridRanker` + `best_passage`), `LegalQAPipeline`, `meteor_score`/`rouge_l_score`/`evaluate_answers` |
| `answer.py` | `NearestAnswerMemory`, `ExtractiveAnswerGenerator`, `TransformersAnswerGenerator` |
| `submission.py` | `answers_to_submission`, `create_submission_files`, `validate_submission`, `load_submission_answers` |

Input: top-k `RankedDocument` (từ `legal.retrieval`) → Output: answer string /
QA submission.

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`, `legal.retrieval`, `legal.prompts`.
