# Định dạng submission — UIT DSC 2026

Mỗi task nộp một file tên `submission.zip`. Bên trong ZIP chỉ có duy nhất
`submission.json` ở thư mục gốc. JSON được mã hóa UTF-8.

## Task 1 — LegalIR

```json
{
  "q_000001": {
    "answer": ["doc_123", "doc_456", "doc_789"]
  }
}
```

Checklist:

- Root là JSON Object, không phải array.
- Mỗi `question_id` xuất hiện đúng một lần và không thiếu câu.
- Mỗi value có đúng trường `answer` dạng `array[string]`.
- Có từ 3 đến tối đa 5 `document_id`, không trùng và đều tồn tại trong corpus.
- **Không được trả hơn 5 ID ở bất kỳ câu nào**; nếu vi phạm, BTC chấm toàn bộ
  submission bằng 0 cho cả Recall và Precision.
- Recall là metric chính. Nếu các đội có Recall bằng nhau, Precision được dùng để phân
  hạng.
- Công thức BTC xem `answer` như tập `Predicted`; vẫn nên giữ thứ tự giảm dần theo độ
  liên quan để kết quả ổn định, nhưng không được trả toàn bộ corpus.

## Task 2 — LegalQA

```json
{
  "147194": {
    "answer": "Câu trả lời bằng văn xuôi tiếng Việt..."
  }
}
```

Checklist:

- Root là JSON Object.
- Mỗi `question_id` xuất hiện đúng một lần và không thiếu câu.
- Mỗi value có đúng trường `answer` dạng string, không phải array/object.
- Giữ nguyên dấu tiếng Việt, căn cứ, số điều/khoản, ngày tháng và điều kiện quan trọng.

Không dùng chung một `submission.zip` cho hai task. Hai output mặc định nằm ở
`submissions/task1/` và `submissions/task2/`.
