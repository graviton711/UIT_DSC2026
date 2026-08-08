# legal.prompts

Prompt dạng YAML — sửa prompt không cần sửa code.

| File | Nội dung |
|---|---|
| `rag_answer.yaml` | Prompt RAG: câu hỏi + ngữ cảnh pháp lý → câu trả lời |
| `instruction.yaml` | Prompt SFT: câu hỏi đơn → câu trả lời |
| `rewrite_query.yaml` | Prompt rewrite query (nâng retrieval) |

API: `load_prompt(name)` → template string từ YAML (key `template`, cached);
`render_prompt(name, **kwargs)` thay placeholder `{{key}}` — giá trị callable được
gọi với kwargs (dùng để format block ngữ cảnh từ `list[Evidence]`).

Dependency: `legal.utils` (PyYAML), stdlib.
