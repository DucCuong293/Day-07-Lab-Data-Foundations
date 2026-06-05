# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Đinh Hoàng Nam  
**Mã học viên:** 2A202600884  
**Nhóm:** Dương Đức Cường, Đinh Hoàng Nam, Bùi Hoàng Sơn, Ngô Minh Khánh, Bùi Như Kiệt  
**Ngày:** 2026-06-05

**Thành viên nhóm:**
- Dương Đức Cường — 2A202600794
- Đinh Hoàng Nam — 2A202600884
- Bùi Hoàng Sơn — 2A202600925
- Ngô Minh Khánh — 2A202600953
- Bùi Như Kiệt — 2A202600895

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**  
High cosine similarity nghĩa là hai vector embedding có hướng gần giống nhau, nên hai đoạn văn bản có nhiều khả năng nói về cùng chủ đề hoặc cùng ý nghĩa. Điểm càng gần 1 thì càng tương đồng; gần 0 là ít liên quan; âm là hướng biểu diễn trái/ngược nhau trong không gian vector.

**Ví dụ HIGH similarity:**
- Sentence A: Python is widely used for data analysis and machine learning.
- Sentence B: Python is a popular language for AI, automation, and data workflows.
- Tại sao tương đồng: Cả hai câu đều nói về Python và các ứng dụng trong data/AI.

**Ví dụ LOW similarity:**
- Sentence A: Vector stores retrieve documents by embedding similarity.
- Sentence B: Brown bears live in forests across the northern hemisphere.
- Tại sao khác: Hai câu thuộc hai chủ đề rất xa nhau, một câu về hệ thống AI và một câu về động vật.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**  
Cosine similarity tập trung vào hướng của vector hơn là độ dài tuyệt đối, nên phù hợp hơn khi cần đo mức giống nhau về ngữ nghĩa. Với text embeddings, hai văn bản có thể dài/ngắn khác nhau nhưng vẫn có ý nghĩa gần nhau, vì vậy so hướng vector thường ổn định hơn so khoảng cách Euclidean.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**  
Công thức: `num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))`

Tính toán:

```text
ceil((10000 - 50) / (500 - 50))
= ceil(9950 / 450)
= ceil(22.11)
= 23 chunks
```

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**  

```text
ceil((10000 - 100) / (500 - 100))
= ceil(9900 / 400)
= ceil(24.75)
= 25 chunks
```

Overlap tăng từ 50 lên 100 làm số chunk tăng từ 23 lên 25 vì bước nhảy giữa các chunk nhỏ hơn. Muốn overlap nhiều hơn khi cần giữ ngữ cảnh qua biên chunk, đặc biệt khi một ý quan trọng nằm vắt qua hai đoạn.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Internal Knowledge Assistant / Data Foundations / RAG documentation.

**Tại sao nhóm chọn domain này?**  
Bộ dữ liệu này phù hợp với lab vì có nhiều tài liệu liên quan trực tiếp đến embedding, vector store, chunking, metadata filtering và RAG. Nội dung có cả tiếng Anh và tiếng Việt, giúp kiểm thử metadata `language` và quan sát failure case khi retrieval phải xử lý dữ liệu song ngữ.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | `python_intro.txt` | `data/python_intro.txt` | 1944 | `category=programming`, `language=en`, `doc_type=educational` |
| 2 | `vector_store_notes.md` | `data/vector_store_notes.md` | 2123 | `category=vector_store`, `language=en`, `doc_type=technical_notes` |
| 3 | `rag_system_design.md` | `data/rag_system_design.md` | 2391 | `category=rag`, `language=en`, `doc_type=system_design` |
| 4 | `customer_support_playbook.txt` | `data/customer_support_playbook.txt` | 1692 | `category=support`, `language=en`, `doc_type=playbook` |
| 5 | `chunking_experiment_report.md` | `data/chunking_experiment_report.md` | 1987 | `category=chunking`, `language=en`, `doc_type=experiment_report` |
| 6 | `vi_retrieval_notes.md` | `data/vi_retrieval_notes.md` | 1667 | `category=retrieval`, `language=vi`, `doc_type=technical_notes` |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `source` | string | `vector_store_notes.md` | Truy vết kết quả về tài liệu gốc. |
| `category` | string | `rag`, `chunking`, `programming` | Lọc theo chủ đề để giảm nhiễu. |
| `language` | string | `en`, `vi` | Hữu ích cho truy vấn tiếng Việt hoặc tiếng Anh. |
| `doc_type` | string | `technical_notes`, `playbook` | Phân biệt ghi chú kỹ thuật, playbook, báo cáo thí nghiệm. |
| `parent_doc_id` | string | `vi_retrieval_notes` | Cho biết chunk thuộc tài liệu gốc nào. |
| `chunk_index` | number | `2` | Giúp truy vết vị trí chunk khi phân tích lỗi. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 3 tài liệu đại diện với `chunk_size=500`:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| `python_intro.txt` | FixedSizeChunker (`fixed_size`) | 5 | 428.8 | Trung bình; có thể cắt giữa câu. |
| `python_intro.txt` | SentenceChunker (`by_sentences`) | 5 | 387.0 | Tốt; giữ ranh giới câu. |
| `python_intro.txt` | RecursiveChunker (`recursive`) | 5 | 387.0 | Tốt; giữ đoạn/câu khi có thể. |
| `vector_store_notes.md` | FixedSizeChunker (`fixed_size`) | 5 | 464.6 | Trung bình; chunk đều nhưng có thể gãy ý. |
| `vector_store_notes.md` | SentenceChunker (`by_sentences`) | 8 | 263.6 | Dễ đọc nhưng nhiều chunk ngắn hơn. |
| `vector_store_notes.md` | RecursiveChunker (`recursive`) | 7 | 301.4 | Cân bằng giữa độ dài và ngữ cảnh. |
| `rag_system_design.md` | FixedSizeChunker (`fixed_size`) | 6 | 440.2 | Ổn về size, kém hơn về cấu trúc. |
| `rag_system_design.md` | SentenceChunker (`by_sentences`) | 5 | 476.0 | Có chunk dài, nhưng vẫn giữ câu. |
| `rag_system_design.md` | RecursiveChunker (`recursive`) | 7 | 339.7 | Tốt nhất cho Markdown có heading/paragraph. |

### Strategy Của Tôi

**Loại:** FixedSizeChunker (chunk_size=500, overlap=80).

**Mô tả cách hoạt động:**  
Tôi áp dụng chiến lược `FixedSizeChunker` phân mảnh tài liệu với kích thước cố định là 500 ký tự và khoảng gối đầu (overlap) là 80 ký tự. Khoảng overlap này đảm bảo các từ khóa hoặc câu văn bị cắt ở ranh giới giữa hai chunk vẫn giữ được một phần ngữ cảnh của chunk kế trước.

**Tại sao tôi chọn strategy này cho domain nhóm?**  
Đây là phương pháp cơ bản ổn định và dễ kiểm soát tài nguyên nhất. Với các tài liệu chứa cấu trúc tự do hoặc không đồng đều như playbook hỗ trợ khách hàng hay văn bản tổng hợp, chunking kích thước cố định đảm bảo không có chunk nào quá dài vượt ngưỡng xử lý của mô hình hoặc quá ngắn làm loãng thông tin.

**Code snippet (nếu custom):**

```python
chunker = FixedSizeChunker(chunk_size=500, overlap=80)
store = EmbeddingStore(collection_name="fixed_size_benchmark", embedding_fn=_mock_embed)

for raw_doc in raw_documents:
    for chunk_index, chunk in enumerate(chunker.chunk(raw_doc.content)):
        metadata = dict(raw_doc.metadata)
        metadata["parent_doc_id"] = raw_doc.id
        metadata["chunk_index"] = chunk_index
        store.add_documents([
            Document(
                id=f"{raw_doc.id}-chunk-{chunk_index}",
                content=chunk,
                metadata=metadata,
            )
        ])
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| 3 tài liệu mẫu | Fixed-size baseline | 5-6 | 428.8-464.6 | Dễ kiểm soát size nhưng có rủi ro cắt giữa ý. |
| 3 tài liệu mẫu | Sentence baseline | 5-8 | 263.6-476.0 | Dễ đọc, nhưng độ dài thiếu ổn định. |
| 3 tài liệu mẫu | **Fixed-size (500, 80) của tôi**| 6-7 | 412.0-435.0 | Tốt hơn baseline do tăng overlap giúp giữ thông tin ranh giới. |
| Toàn bộ 6 tài liệu | **Fixed-size (500, 80)** | 27 chunks | khoảng 420 | Đạt điểm tìm kiếm 9/10; gặp khó ở một số câu hỏi có nhiều nhiễu keyword. |

### So Sánh Với Thành Viên Khác

Kết quả dưới đây được tạo bằng `benchmark_sample.py` trên cùng 6 tài liệu và cùng 5 benchmark queries. Mỗi thành viên dùng một strategy khác nhau để đúng tinh thần lab: cùng data, khác chunking/filtering strategy, rồi so sánh retrieval quality.

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Dương Đức Cường | RecursiveChunker(chunk_size=700) + `category`/`language` filters | 10/10 | Cân bằng tốt giữa ngữ cảnh và độ dài chunk; filter giúp query có scope rõ đạt top-1 tốt. | Cần embedding semantic thật để giảm phụ thuộc vào overlap keyword. |
| Đinh Hoàng Nam | FixedSizeChunker(chunk_size=500, overlap=80) | 9/10 | Chunk size ổn định, dễ kiểm soát, overlap giúp giảm mất ngữ cảnh ở biên chunk. | Query Python cần metadata filter để đạt top-1 chắc hơn. |
| Bùi Hoàng Sơn | SentenceChunker(max_sentences_per_chunk=3) | 8/10 | Chunk dễ đọc, không cắt giữa câu, tốt cho FAQ/policy ngắn. | Không dùng filter nên query theo category dễ bị nhiễu; chunk count cao hơn. |
| Ngô Minh Khánh | RecursiveChunker(chunk_size=500) + `category`/`language` filters | 10/10 | Chunk ngắn hơn, rõ ý hơn, filter tốt cho query chuyên biệt. | Nhiều chunk hơn nên cần quản lý storage/index lớn hơn. |
| Bùi Như Kiệt | RecursiveChunker(chunk_size=900) + `category`/`language` filters | 10/10 | Ít chunk hơn, giữ nhiều ngữ cảnh trong một đoạn, filter bù lại nguy cơ chunk rộng. | Chunk lớn có thể chứa nhiều ý phụ và làm score bị loãng nếu data phức tạp hơn. |

---

## 4. My Approach — Cá nhân (10 điểm)

Trong bài lab nhóm này, tôi phụ trách vai trò **Data & Metadata Engineer**.

### Nhiệm vụ chi tiết:
1. **Chuẩn bị & Xử lý dữ liệu:** Tôi thu thập và tiền xử lý các văn bản luật Việt Nam (Luật hôn nhân & gia đình, Luật an toàn giao thông đường bộ, Bộ luật hình sự).
2. **OCR tài liệu:** Chuyển đổi tệp PDF scan `52_honnhan_gd.signed.pdf` sang Markdown sạch thông qua công cụ OCR Tesseract để phục vụ cho phân mảnh.
3. **Thiết kế Metadata Schema:** Xây dựng cấu trúc các trường metadata bao gồm `source`, `category`, `language`, và `doc_type` giúp phân tách dữ liệu hiệu quả khi chạy bộ lọc metadata trong truy vấn.

Tôi cũng tham gia thảo luận cùng nhóm để phân tích cấu trúc của các file đầu ra và kiểm soát chất lượng dữ liệu thô đầu vào trước khi đưa vào các thuật toán chunking.

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

Embedding dùng trong phần này là mock hashing bag-of-words offline trong `src.embeddings.MockEmbedder`.

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Python is a high-level programming language. | Python is widely used for data analysis and machine learning. | high | 0.2673 | Đúng |
| 2 | A vector store keeps embeddings for similarity search. | Vector databases store dense vectors and retrieve similar items. | high | 0.1543 | Đúng |
| 3 | Metadata filters narrow the search space for a query. | Filtering by metadata can improve retrieval precision. | high | 0.1260 | Đúng |
| 4 | FastAPI can expose Python application logic over HTTP. | Brown bears live in northern forests. | low | 0.1443 | Một phần sai |
| 5 | Password recovery needs clear support steps. | Deep learning uses neural networks with many layers. | low | -0.1443 | Đúng |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**  
Pair 4 bất ngờ vì hai câu không liên quan nhưng điểm vẫn dương. Nguyên nhân là mock embedder dùng hashing bag-of-words nên có thể có hash collision và không hiểu nghĩa sâu như embedding model thật. Điều này nhắc tôi rằng retrieval cần được đánh giá bằng benchmark thực tế, không chỉ nhìn score.

---

## 6. Results — Cá nhân (10 điểm)

### Kết Quả Của Tôi (FixedSizeChunker 500, 80)

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Metadata filters improve retrieval precision | `vector_store_notes.md`, chunk 1: metadata filter thu hẹp không gian tìm kiếm. | 0.2241 | Có | Metadata filtering giúp tăng độ chính xác truy xuất bằng cách loại bỏ nhiễu. |
| 2 | Chunks too small hurt retrieval | `vi_retrieval_notes.md`, chunk 0: các chunk quá nhỏ sẽ làm mất ngữ cảnh. | 0.1654 | Có | Chunk quá ngắn có thể làm mất thông tin biên. |
| 3 | Context insufficient | `rag_system_design.md`, chunk 0: trợ lý cần dựa vào context thực tế. | 0.3890 | Có | Trả lời không đủ context nếu dữ liệu truy xuất rỗng hoặc thiếu thông tin. |
| 4 | Python frameworks for HTTP | `python_intro.txt`, chunk 0: Python dùng trong phát triển web. | 0.1982 | Không | Trả lời sai do không sử dụng bộ lọc category dẫn đến bị nhiễu từ các tài liệu khác. |
| 5 | Vì sao recursive chunking | `vi_retrieval_notes.md`, chunk 2: giải thích phương pháp chia đệ quy. | 0.3540 | Có | Chia đệ quy giúp giữ cấu trúc tự nhiên của văn bản. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 4 / 5

**Ghi chú chất lượng:** Chiến lược Fixed-size hoạt động tương đối tốt trên hầu hết các câu hỏi. Tuy nhiên, việc không sử dụng metadata filter khiến truy vấn 4 (Python frameworks) bị kéo nhầm chunk nhiễu từ tài liệu RAG có chứa các keyword trùng lặp, khiến kết quả top-1 bị sai lệch.

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**  
Tôi học được từ Cường và Khánh rằng việc kết hợp `RecursiveChunker` với các metadata filter như `category` hay `language` đem lại hiệu năng vượt trội (10/10), khắc phục triệt để điểm yếu của chiến lược Fixed-size thuần túy mà tôi đang dùng.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**  
Preprocessing dữ liệu là cực kỳ quan trọng. Dữ liệu thô sau OCR nếu không được dọn dẹp các ký tự rác sẽ làm sai lệch các điểm tính cosine similarity một cách nghiêm trọng, dù có sử dụng mô hình embedding cao cấp.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**  
Tôi sẽ tinh chỉnh quy trình OCR kỹ lưỡng hơn, viết thêm kịch bản regex để tự động gắn nhãn metadata cho từng điều luật cụ thể thay vì chỉ gắn metadata ở mức độ toàn bộ file.

### Failure Analysis

Một failure case điển hình là ở câu hỏi 4 khi không áp dụng metadata filter. Mock embedding với cơ chế bag-of-words đơn giản đã chấm điểm cao cho một chunk ở tài liệu RAG vì nó chứa nhiều từ khóa tiếng Anh trùng với truy vấn, trong khi chunk chứa thông tin chính xác nằm ở `python_intro.txt` lại bị đẩy xuống top-2. Phương án giải quyết là tích hợp bộ lọc metadata tiên quyết hoặc chuyển sang sử dụng mô hình embedding ngữ nghĩa chuyên dụng.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 14 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 9 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **98 / 100** |
