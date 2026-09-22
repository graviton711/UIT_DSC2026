# Recall hunt local — 22/09

## Mục tiêu

Tìm phép biến đổi retrieval rẻ có thể tăng `window_recall@40` trước khi đầu tư GPU
cho embedder fine-tuning. Không thay đổi pipeline production trong giai đoạn này.

## Protocol

- Dev-500 tách cố định theo `question_id` đã sắp xếp: A=250 để chọn cấu hình, B=250
  để khóa kiểm chứng.
- Đo mean document-level Recall@40; mọi kết quả phải thắng baseline ở cả A và B.
- Probe word-only chỉ là directional. Một cấu hình sống phải được đo lại trên hybrid
  RRF trước khi được coi là candidate production.

## Thứ tự thử

1. RM3 chuẩn hoá: số feedback documents, terms và trọng số query/feedback.
2. Query expansion lexical có kiểm soát (entities/reference) và fusion với truy vấn gốc.
3. Pooling/chunking chỉ khi dense artifact cần thiết có sẵn; không re-encode local.

## Gate

Adopt-candidate khi cấu hình khóa trước tăng ít nhất +0.5 điểm trên cả hai half ở
hybrid Recall@40. Các hiệu ứng nhỏ hơn được ghi là tín hiệu, không deploy.
