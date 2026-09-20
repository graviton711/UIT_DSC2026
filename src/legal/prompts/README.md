# legal.prompts

Prompt dùng YAML — sửa prompt không cần sửa code.

| File | Nội dung |
|---|---|
| `rag_answer.yaml` | Prompt RAG: câu hỏi + ngữ cảnh pháp luật + câu trả lời |
| `instruction.yaml` | Prompt SFT: câu hỏi đơn + câu trả lời |
| `rewrite_query.yaml` | Prompt rewrite query (nâng retrieval) |
| `llm_fixer.yaml` | Prompt LLM fixer (sibling resolver sau-LTR) |
| `llm_score_pointwise.yaml` | Prompt pointwise score probe — LLM chấm điểm [0,1] từng (query, doc) độc lập, JSON `"score"` |

API: `load_prompt(name)` + template string từ YAML (key `template`, cached);
`render_prompt(name, **kwargs)` thay placeholder `{{key}}` — giá trị callable
được gọi với kwargs (dùng để format block ngữ cảnh từ `list[Evidence]`);
`load_prompt_payload(name)` trả payload đầy đủ (system_prompt + few-shot)
cho LLM fixer.

Dependency: `legal.utils` (PyYAML), stdlib.
