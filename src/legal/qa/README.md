# legal.qa — LegalQA (Task 2)

Trách nhiệm: trả lời câu hỏi pháp luật bằng câu trả lời dạng văn xuôi (điểm METEOR/ROUGE-L trên private-official).

## Cấu trúc

| File | Trách nhiệm |
| --- | --- |
| `cli.py` | CLI 6 lệnh: inspect, evaluate, predict, validate, prepare-sft, train |
| `pipeline.py` | `QAExample`/`Evidence`, `load_qa_examples`, `EvidenceRetriever`, `LegalQAPipeline`, metrics (METEOR/ROUGE), submission (validate/create) |
| `generation.py` | 3 generator: `NearestAnswerMemory` (near-duplicate), `ExtractiveAnswerGenerator` (baseline no-download), `TransformersAnswerGenerator` (HF local) |
| `prompts.py` | `rag_prompt` (RAG), `instruction_prompt` (SFT) |
| `training.py` | `prepare_sft_records` (SFT records), `train_generator` (LoRA fine-tune) |

## Interface với module khác

- Input: `Document` từ `legal.core`; config YAML từ `legal.core.config`.
- Output: `submissions/qa/` (question_id, question, answer).
- Không import `legal.ir`; không bị `legal.ir` import.
- Mọi import ngoài chỉ qua `legal.core` re-export (không import sâu).

## Quyết định kỹ thuật

- `NearestAnswerMemory`: TF-IDF char_wb, chỉ dùng khi `memory.enabled=true`.
- `ExtractiveAnswerGenerator`: deterministic, không cần download — mặc định.
- `TransformersAnswerGenerator`: lazy import torch/transformers, hỗ trợ PEFT adapter, seq2seq hoặc causal.
- `train_generator`: LoRA r=16 trên q/k/v/o proj, fp16/bf16 tự chọn theo GPU.
