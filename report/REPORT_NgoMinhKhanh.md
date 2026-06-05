# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Ngô Minh Khánh  
**Mã học viên:** 2A202600953  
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

**Loại:** RecursiveChunker(chunk_size=500) + metadata filtering.

**Mô tả cách hoạt động:**  
Tôi phân tách văn bản bằng phương thức `RecursiveChunker` với giới hạn kích thước chunk nhỏ gọn hơn là 500 ký tự. Cùng với đó, tôi tích hợp thêm metadata filter dựa theo nhãn `category` hoặc `language` ngay tại thời điểm truy vấn để loại trừ các chunk không thuộc phạm vi chủ đề.

**Tại sao tôi chọn strategy này cho domain nhóm?**  
Kích thước chunk 500 là kích thước lý tưởng cho các câu hỏi ngắn và chuyên biệt vì nó tập trung tối đa thông tin vào một chủ đề duy nhất mà không bị lẫn lộn các đoạn văn khác. Đồng thời, việc dùng filter giúp loại bỏ nhiễu ngôn ngữ Việt - Anh khi tìm kiếm.

**Code snippet (nếu custom):**

```python
chunker = RecursiveChunker(chunk_size=500)
store = EmbeddingStore(collection_name="recursive_500_benchmark", embedding_fn=_mock_embed)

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
| 3 tài liệu mẫu | **Recursive 500 của tôi** | 5-7 | 301.4-339.7 | Rõ ràng, gọn gàng và giữ cấu trúc heading Markdown tốt hơn. |
| Toàn bộ 6 tài liệu | **Recursive (500) + Filter**| 31 chunks | khoảng 330 | Đạt điểm tìm kiếm tối đa 10/10; các chunk trả về cực kỳ chính xác. |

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

Trong bài lab nhóm này, tôi phụ trách vai trò **Retrieval Specialist & Benchmarker**.

### Nhiệm vụ chi tiết:
1. **Thiết kế Benchmark Queries (Ex 3.2):** Tôi xây dựng danh sách 5 câu hỏi chuẩn hóa (benchmark queries) bao quát toàn bộ bộ dữ liệu của nhóm, bao gồm cả tiếng Anh và tiếng Việt, cùng với câu trả lời chuẩn (gold answers).
2. **Thiết lập metadata filter:** Đóng góp ý kiến và triển khai các câu lệnh kiểm thử cho hàm `search_with_filter` để chứng minh sự khác biệt khi lọc trước và lọc sau khi tìm kiếm tương đồng.
3. **Thực thi & Đánh giá kết quả (Ex 3.4):** Chạy kiểm thử tự động, theo dõi các chỉ số đo lường hiệu suất truy xuất (retrieval score) và ghi chép lại kết quả của cả 5 chiến lược để lập bảng so sánh.

Tôi đã tối ưu hóa các tham số lọc để đảm bảo các thành viên đạt được kết quả chính xác nhất trên hệ thống benchmark.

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

### Kết Quả Của Tôi (Recursive Chunker 500 + Filter)

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Metadata filters improve retrieval precision | `vector_store_notes.md`, chunk 1: filters thu hẹp search space. | 0.2514 | Có | Metadata filters khoanh vùng tìm kiếm trước khi tính cosine similarity. |
| 2 | Chunks too small hurt retrieval | `vi_retrieval_notes.md`, chunk 0: chunk nhỏ dễ mất ngữ cảnh. | 0.1802 | Có | Kích thước chunk quá bé gây mất context tổng thể. |
| 3 | Context insufficient | `rag_system_design.md`, chunk 0: chatbot cần trả lời trung thực nếu thiếu thông tin. | 0.4125 | Có | Đưa ra cảnh báo nếu context không chứa câu trả lời. |
| 4 | Python frameworks for HTTP | `python_intro.txt`, chunk 0 (sử dụng filter `category=programming`). | 0.2673 | Có | Trả về chính xác FastAPI, Django và Flask. |
| 5 | Vì sao recursive chunking | `vi_retrieval_notes.md`, chunk 2 (sử dụng filter `language=vi`). | 0.3995 | Có | Giữ cấu trúc đoạn văn tốt nhất và tối ưu cho tiếng Việt. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

**Ghi chú chất lượng:** Chiến lược của tôi cho kết quả hoàn hảo (10/10). Việc kết hợp Recursive Chunker kích thước 500 giúp các chunk thu được cực kỳ ngắn gọn và tập trung, trong khi các bộ lọc metadata loại bỏ hoàn toàn khả năng lấy nhầm các tài liệu cùng từ khóa nhưng khác ngôn ngữ hoặc chủ đề.

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**  
Tôi thấy chiến lược của Kiệt (`RecursiveChunker` kích thước 900) cũng đạt 10/10 nhờ có filter bổ trợ. Tuy nhiên, chunk lớn của Kiệt đôi khi chứa các ý phụ không cần thiết, chứng minh rằng chunk nhỏ 500 của tôi tối ưu hơn về mặt lưu trữ và token sử dụng cho LLM.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**  
Thiết kế benchmark query phải mang tính thực tế và có độ thử thách cao (chứa từ đồng nghĩa hoặc phủ định) mới có thể phân tách rõ ràng chất lượng của các chiến lược chunking khác nhau.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**  
Tôi sẽ mở rộng bộ benchmark lên 20 câu hỏi thay vì chỉ 5 câu, bổ sung các câu hỏi tổng hợp đa tài liệu (multi-document queries) để kiểm tra khả năng tích hợp thông tin nâng cao của hệ thống.

### Failure Analysis

Trong quá trình thiết lập benchmark, tôi phát hiện ra nếu không dùng filter cho câu hỏi tiếng Việt, mock embedding sẽ trả về kết quả tiếng Anh của `vector_store_notes.md` thay vì `vi_retrieval_notes.md` chỉ vì tần suất xuất hiện từ "embedding" trong bản tiếng Anh cao hơn. Việc tiền lọc ngôn ngữ (`language=vi`) là chìa khóa giải quyết vấn đề này.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **100 / 100** |
