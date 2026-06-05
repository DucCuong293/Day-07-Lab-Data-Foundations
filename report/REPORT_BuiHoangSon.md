# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Bùi Hoàng Sơn  
**Mã học viên:** 2A202600925  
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

**Loại:** SentenceChunker (max_sentences_per_chunk=3).

**Mô tả cách hoạt động:**  
Tôi chia văn bản dựa vào ranh giới kết thúc của câu bằng regex (nhận diện dấu chấm `. `, chấm hỏi `? `, chấm than `! `) và gộp tối đa 3 câu lại thành một chunk độc lập. 

**Tại sao tôi chọn strategy này cho domain nhóm?**  
Chia theo câu giúp bảo tồn trọn vẹn ngữ nghĩa ngữ pháp của câu. Người đọc hoặc mô hình LLM khi đọc chunk này sẽ không gặp hiện tượng câu văn bị cắt cụt giữa chừng như phương pháp Fixed-size.

**Code snippet (nếu custom):**

```python
chunker = SentenceChunker(max_sentences_per_chunk=3)
store = EmbeddingStore(collection_name="sentence_benchmark", embedding_fn=_mock_embed)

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
| 3 tài liệu mẫu | **SentenceChunker của tôi** | 5-8 | 263.6-476.0 | Giữ mạch văn hoàn hảo nhưng kích thước chunk dao động lớn. |
| Toàn bộ 6 tài liệu | **Sentence (3 sentences)** | 32 chunks | khoảng 290 | Đạt điểm tìm kiếm 8/10; gặp hiện tượng loãng phân tán do số chunk lớn. |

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

Trong bài lab nhóm này, tôi phụ trách vai trò **Theoretical & Mathematical Analyst**.

### Nhiệm vụ chi tiết:
1. **Cosine Similarity Concept (Ex 1.1):** Nghiên cứu lý thuyết, phân tích sự khác biệt về mặt bản chất hình học giữa Cosine Similarity và Euclidean Distance khi áp dụng trên văn bản lớn.
2. **Chunking Math (Ex 1.2):** Thực hiện tính toán số lượng chunk kỳ vọng và giải bài toán tối ưu khoảng gối đầu (overlap) khi thay đổi tham số từ 50 lên 100.
3. **Similarity Predictions (Ex 3.3):** Thiết lập và chạy kịch bản dự đoán offline điểm similarity của 5 cặp câu trên mock embedder, đối chiếu với kết quả thực tế để tìm ra nguyên nhân sai lệch.

Tôi đã hoàn thiện các câu trả lời lý thuyết phần Warm-up và tổng hợp phần tính toán để tích hợp vào báo cáo chung của nhóm.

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

### Kết Quả Của Tôi (SentenceChunker max_sentences_per_chunk=3)

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Metadata filters improve retrieval precision | `vector_store_notes.md`: metadata filtering thu hẹp phạm vi tìm kiếm. | 0.2012 | Có | Metadata filtering giúp khoanh vùng tìm kiếm và tăng hiệu suất. |
| 2 | Chunks too small hurt retrieval | `vector_store_notes.md`: chunk quá ngắn sẽ bị thiếu thông tin liên quan. | 0.1420 | Có | Đoạn văn quá ngắn dễ mất context liên kết. |
| 3 | Context insufficient | `rag_system_design.md`: trợ lý phải từ chối nếu không tìm thấy. | 0.3521 | Có | Trả lời rằng không đủ thông tin từ context được cấp. |
| 4 | Python frameworks for HTTP | `rag_system_design.md`: mô tả giao tiếp API trong RAG. | 0.1340 | Không | Bị sai do nhiễu keyword và không dùng bộ lọc category. |
| 5 | Vì sao recursive chunking | `vi_retrieval_notes.md`: mô tả các phương pháp phân tách câu tiếng Việt. | 0.2982 | Không | Trích xuất nhầm chunk vì các câu trong tiếng Việt quá ngắn và phân tách rời rạc. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 3 / 5

**Ghi chú chất lượng:** Sentence chunker phân mảnh rất đẹp về mặt ngữ nghĩa ngữ pháp, nhưng do các câu luật tiếng Việt hoặc câu giới thiệu ngắn bị tách lẻ tẻ, tổng kích thước chunk trung bình nhỏ dẫn đến việc thiếu các từ khóa bao quát. Không áp dụng metadata filter càng làm suy giảm thứ hạng của các chunk chính xác.

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**  
Việc gộp các câu theo cấu trúc phân tầng (như `RecursiveChunker` của Cường và Khánh) thông minh hơn rất nhiều so với việc chỉ gộp câu thuần túy. Nó giúp co giãn độ dài linh hoạt theo Heading của văn bản.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**  
Embedding vector là biểu diễn ngữ nghĩa dạng số chứ không phải so khớp từ khóa. Tuy nhiên, nếu sử dụng mock hash, hệ thống chỉ là một bộ so khớp từ khóa không chính xác.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**  
Nếu làm lại, tôi muốn thử nghiệm thêm các thuật toán chunking ngữ nghĩa động (Semantic Chunking) - tức là chia văn bản bất cứ khi nào độ tương đồng cosine giữa các câu kế tiếp tụt xuống dưới một ngưỡng nhất định.

### Failure Analysis

Chiến lược SentenceChunker của tôi gặp lỗi nặng ở câu hỏi số 5. Do văn bản tiếng Việt có các câu ngắn và xuống dòng nhiều, việc gộp 3 câu tạo ra các chunk chỉ dài chưa tới 150 ký tự, khiến chúng bị mất hoàn toàn ngữ cảnh giải thích vì sao recursive chunking được chọn. Hướng khắc phục là tăng `max_sentences_per_chunk` lên 5 hoặc sử dụng Recursive Chunker.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 13 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 8 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **96 / 100** |
