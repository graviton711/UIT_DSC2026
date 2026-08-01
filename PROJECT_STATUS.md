# Trạng thái bàn giao

Ngày rà soát: 01/08/2026.

## Kết luận

Workspace ban đầu chỉ triển khai Task 1 và tạo sai schema submission. Task 2 chưa có
code. Sau khi rà soát, cả hai task đã có pipeline chạy được từ dữ liệu đầu vào đến ZIP
hợp lệ trên fixture.

## Đã hoàn thành — Task 1 LegalIR

- Đọc đúng question mapping của BTC và trường nhãn `answer`.
- Đọc đúng `passage` trong `context_*.json`.
- Đọc trực tiếp `selected-contexts.zip`, JSON, JSONL hoặc thư mục context.
- Hybrid word TF-IDF, character TF-IDF, đặc trưng số hiệu/Điều/Khoản và dense retrieval
  tùy chọn.
- Chọn passage cho văn bản dài, hard-negative mining, feature reranker, transformer
  reranker và LoRA.
- Hỗ trợ toàn bộ nhãn ở 37 dòng warm-up có nhiều document ID.
- MRR, Recall@3, Recall@10, GroupKFold theo tập document đúng.
- Submission đúng schema `question_id -> {"answer": [document_id, ...]}`.
- Validator kiểm tra đủ ID, tối thiểu 3 văn bản, ID tồn tại, không trùng, UTF-8 và cấu
  trúc ZIP.

## Đã hoàn thành — Task 2 LegalQA

- Loader riêng cho `answer` dạng chuỗi.
- Tái sử dụng hybrid retrieval của Task 1 để lấy văn bản và passage làm căn cứ.
- Baseline trích xuất chạy offline; tùy chọn nearest-answer chỉ kích hoạt cho câu gần
  trùng ở ngưỡng cao.
- Chế độ retrieval-augmented Transformer và generator LoRA.
- Công cụ chuẩn bị SFT, fine-tune và inference.
- METEOR exact-token tiếng Việt và ROUGE-L local; không dùng reference của tập đang
  đánh giá làm answer memory.
- Submission đúng schema `question_id -> {"answer": "..."}` và validator ZIP.

## Đã kiểm thử

- Unit tests và static analysis cho cả hai package.
- Task 1: inspect, GroupKFold, train feature reranker, evaluate, predict và validate.
- Task 2: inspect, evaluate, predict, validate và prepare-SFT.
- Hai ZIP sample chỉ có một file `submission.json` ở thư mục gốc.

## Chưa thể làm khi thiếu dữ liệu BTC

- Chưa index/train trên khoảng 8.500 văn bản vì `selected-contexts.zip` chưa có.
- Chưa có `train.json`, `public-official.json`, `private-official.json` cho từng task.
- Chưa thể báo MRR/Recall@3 hoặc METEOR/ROUGE-L chính thức.
- Chưa thể chọn trọng số, checkpoint và ngưỡng cuối cùng bằng validation thật.

Các điểm trên fixture chỉ chứng minh pipeline thực thi đúng, không phải điểm cuộc thi.
