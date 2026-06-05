# Hướng Dẫn Demo: Trợ Lý Tra Cứu Văn Bản Luật Bằng RAG

## Chạy App

```bash
python -m streamlit run streamlit_app.py
```

Nếu app đang chạy sẵn, chỉ cần refresh trình duyệt tại:

```text
http://localhost:8502
```

## Bộ Dữ Liệu Luật Đang Dùng

Trong sidebar, chọn `Bộ dữ liệu = Pháp luật Việt Nam`. App sẽ lập chỉ mục 4 file chính:

```text
data/52_honnhan_gd.signed.md
data/Luật Trật tự, an toàn giao thông đường bộ.md
data/luat_dan_su_hinh_su.md
data/pdf_text.txt
```

File `52_honnhan_gd.signed.md` được OCR từ PDF scan:

```text
data/52_honnhan_gd.signed.pdf
```

Lệnh OCR đã dùng:

```bash
python scripts/ocr_pdf_to_md.py data/52_honnhan_gd.signed.pdf data/52_honnhan_gd.signed.md --tessdata-dir tessdata --lang vie+eng
```

## Luồng Hoạt Động

Demo mô phỏng pipeline RAG đầy đủ:

1. Nạp file `.md` / `.txt` trong thư mục `data/`
2. Gắn metadata cho từng file: `source`, `category`, `language`, `doc_type`
3. Chia văn bản thành chunk bằng `RecursiveChunker`, `FixedSizeChunker`, hoặc `SentenceChunker`
4. Tạo embedding cho từng chunk
5. Lưu embedding vào `EmbeddingStore`
6. Embed câu hỏi của người dùng
7. Tìm top-k chunk liên quan nhất bằng cosine similarity
8. Lọc metadata nếu người dùng chọn lĩnh vực luật cụ thể
9. Sinh câu trả lời từ các chunk đã truy xuất

## Nên Chọn Chức Năng Nào?

- `Hỏi đáp & truy xuất`: dùng để đặt câu hỏi luật và xem app lấy căn cứ từ file/chunk nào.
- `Kiểm tra chunks`: dùng để kiểm tra văn bản bị chia ra sao, có cắt sai điều/khoản không.
- `Độ tương đồng`: dùng để hiểu cách embedding đo độ giống nhau giữa hai câu.
- `Đánh giá`: dùng để chạy bộ câu hỏi cố định và xem app tìm đúng nguồn không.
- `So sánh chiến lược`: dùng để so sánh các cách chunking/filtering của nhóm.
- `Luồng xử lý`: dùng khi cần thuyết trình pipeline từ dữ liệu đầu vào đến câu trả lời.

## Chọn Embedding

- `Mock embeddings (offline)`: nên dùng khi muốn demo ổn định, không cần API, không tốn tiền.
- `OpenAI embeddings`: chỉ chọn nếu project OpenAI có quyền dùng model embedding.
- `Local MiniLM`: dùng nếu máy đã cài `sentence-transformers`.

Với tình trạng API hiện tại của bạn, cấu hình khuyến nghị là:

```text
EMBEDDING_PROVIDER=mock
OPENAI_CHAT_MODEL=gpt-4o-mini
```

Như vậy app vẫn có thể dùng GPT-4o mini để diễn giải câu trả lời, còn phần tìm kiếm vector chạy offline.

## Câu Hỏi Demo Gợi Ý

```text
Điều kiện kết hôn theo Luật hôn nhân và gia đình là gì?
```

```text
Luật Trật tự, an toàn giao thông đường bộ quy định phạm vi điều chỉnh là gì?
```

```text
Cơ sở của trách nhiệm hình sự là gì?
```

```text
Đất sử dụng ổn định lâu dài gồm những loại nào?
```

## Cách Đọc Kết Quả

- `Câu trả lời`: phần trả lời cuối cùng, được tạo từ các chunk truy xuất.
- `Các chunk được truy xuất`: bảng căn cứ, cho biết file nguồn, lĩnh vực, chunk index và điểm liên quan.
- `Điểm liên quan`: càng cao thì câu hỏi càng gần chunk đó về mặt embedding.
- `Nguồn top-1`: file app tin là liên quan nhất.
- `Top-3 đúng nguồn`: dùng để đánh giá app có tìm đúng vùng văn bản luật không.
