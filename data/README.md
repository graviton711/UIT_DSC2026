# Bố trí dữ liệu cuộc thi

Kho văn bản pháp luật đặt riêng cho từng task:

```text
legalir/train.json
legalir/public_test/public-official.json
legalir/private-official.json
legalir/selected_contexts/
legalqa/train.json
legalqa/public_test/public-official.json
legalqa/private-official.json
legalqa/selected_contexts/
```

Không đổi nội dung file BTC. Nếu tên file phát hành khác, sửa đường dẫn trong YAML.
`selected_contexts/` là thư mục giải nén từ `selected-contexts.zip`, chứa cấp con `selected-contexts/` với các tệp `context_*.json`.
`sample/` chỉ dùng để kiểm tra code và submission, không dùng để ước lượng điểm thi.
