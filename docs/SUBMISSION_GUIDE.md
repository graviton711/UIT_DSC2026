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
- Có ít nhất 3 `document_id`, không trùng và đều tồn tại trong corpus.
- Thứ tự là thứ hạng giảm dần; phần tử đầu quan trọng nhất đối với MRR.
- Nên trả toàn bộ corpus đã xếp hạng nếu tài nguyên cho phép.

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
