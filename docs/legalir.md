# Task 1 – Legal Information Retrieval (LegalIR)

> UIT DATA SCIENCE CHALLENGE 2026  
> *Truy vấn thông tin pháp luật tiếng Việt*

| Hạng mục | Nội dung |
| --- | --- |
| Mục tiêu | Với một câu hỏi pháp luật, hệ thống xác định văn bản hành chính/pháp lý chứa thông tin cần thiết và trả về ID của văn bản đó. |
| Quy mô dữ liệu | Khoảng 8.500 văn bản hành chính + 10.000 câu hỏi. |

## 1. Mô tả bài toán

- **Input:** một câu hỏi tiếng Việt cần truy vấn thông tin pháp luật.
- **Output:** ID của văn bản có thông tin cần thiết để trả lời câu hỏi.

```json
{
  "id": {
    "question": "Việc tổ chức vận động, tiếp nhận, sử dụng nguồn đóng góp tự nguyện được thực hiện dựa trên nguyên tắc nào?",
    "answer": ["177504"]
  }
}
```

## 2. Cấu trúc dữ liệu cung cấp

| Tệp | Nội dung |
| --- | --- |
| `train.json` | Tập dữ liệu huấn luyện cho các đội phát triển phương pháp. |
| `public_test/public-official.json` | Tập dữ liệu dùng trong giai đoạn Public Test theo cấu hình chính thức. |
| `private_test/private-official.json` | Tập dữ liệu chính thức của Private Test (2.080 câu — vòng hiện tại). |
| `selected_contexts/selected-contexts/*.json` | Kho văn bản được chọn, đã giải nén từ `selected-contexts.zip`; gồm nhiều tệp `context_*.json`. |

## 3. Ví dụ cấu trúc một văn bản

### `context_*.json`

- `id`: mã định danh duy nhất của văn bản.
- `name`: tiêu đề văn bản.
- `link`: đường dẫn nguồn.
- `passage`: nội dung văn bản được sử dụng để truy vấn.

```json
{
  "link": "https://thuvienphapluat.vn/van-ban/Bo-may-hanh-chinh/Quyet-dinh-5868-QD-BYT-2018-co-cau-to-chuc-cua-Vu-Trang-thiet-bi-va-Cong-trinh-y-te-396608.aspx",
  "name": "Quyet-dinh-5868-QD-BYT-2018-co-cau-to-chuc-cua-Vu-Trang-thiet-bi-va-Cong-trinh-y-te-396608",
  "passage": "BỘ Y TẾ\\r\\n\\n  -------\\n\\nCỘNG HÒA XÃ HỘI\\r\\n\\n  CHỦ NGHĨA VIỆT NAM\\r\\n\\n  Độc lập - Tự do - Hạnh phúc \\r\\n\\n  ---------------\\n\\nSố: 5868/QĐ-BYT\\n\\nHà Nội, ngày 28\\r\\n\\n  tháng 9 năm 2018\\n\\n\\n\\nQUYẾT ĐỊNH\\n\\nQUY\\r\\n\\nĐỊNH CHỨC NĂNG, NHIỆM VỤ, QUYỀN HẠN VÀ CƠ CẤU TỔ CHỨC CỦA VỤ TRANG THIẾT BỊ VÀ CÔNG\\r\\n\\nTRÌNH Y TẾ THUỘC BỘ Y TẾ\\n\\nBỘ TRƯỞNG BỘ Y TẾ\\n\\nCăn cứ Nghị định số 75/2017/NĐ-CP … - Lưu: VT, TCCB, TTB, PC.\\n\\nBỘ TRƯỞNG\\n\\n\\r\\n\\n  Nguyễn Thị Kim Tiến\\n\\n",
  "id": 740
}
```

## 4. Đánh giá tác vụ

> **Cập nhật theo thông báo BTC ngày 03/08/2026:** thông tin MRR/Recall@3 trước đó đã
> được thay thế. Recall là độ đo chính; Precision là độ đo phụ để phân hạng khi Recall
> bằng nhau.

Với mỗi câu hỏi, gọi `Relevant` là tập `document_id` đúng và `Predicted` là tập ID hệ
thống trả về:

```text
Recall    = |Relevant ∩ Predicted| / |Relevant|
Precision = |Relevant ∩ Predicted| / |Predicted|
```

Điểm cuối cùng là trung bình Recall và Precision trên toàn bộ câu hỏi. Nếu hệ thống
không trả văn bản nào, Precision của câu đó bằng 0.

| Độ đo | Vai trò | Mô tả |
| --- | --- | --- |
| Recall | Độ đo chính | Đo tỷ lệ văn bản đúng được hệ thống truy xuất. Recall càng cao càng tốt. |
| Precision | Độ đo phụ | Đo tỷ lệ văn bản hệ thống trả về là đúng; dùng để phân hạng khi Recall bằng nhau. |

Ràng buộc bắt buộc: nếu bất kỳ câu hỏi nào có hơn 5 `document_id` trong `answer`, toàn
bộ submission nhận Recall = 0 và Precision = 0.

> Quy ước nội bộ (số nào dùng công thức gì, trên tập câu nào, số nào được so
> với số nào): xem `docs/metric-conventions.md` — nguồn duy nhất, đọc trước
> khi so sánh 2 con số bất kỳ.

## 5. Định dạng nộp bài

`submission.json` phải là JSON Object; mỗi khóa là `question_id` và mỗi value có
trường `answer` là danh sách `document_id` đã xếp hạng:

```json
{
  "q_000001": {
    "answer": ["doc_123", "doc_456", "doc_789"]
  }
}
```

Mỗi danh sách có từ 3 đến tối đa 5 ID, không trùng và chỉ chứa ID tồn tại trong corpus.
Nén duy nhất file này ở thư mục gốc của `submission.zip`.
