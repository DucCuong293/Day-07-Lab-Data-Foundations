# Phân Chia Nhiệm Vụ Nhóm - Lab 7: Embedding & Vector Store

**Tên nhóm:** Nhóm 7 (Day-07-Lab-Data-Foundations)
**Thành viên:**
1. Dương Đức Cường — 2A202600794 (Trưởng nhóm)
2. Đinh Hoàng Nam — 2A202600884
3. Bùi Hoàng Sơn — 2A202600925
4. Ngô Minh Khánh — 2A202600953
5. Bùi Như Kiệt — 2A202600895

---

## Bảng Phân Công Nhiệm Vụ Chi Tiết

| Thành viên | Vai trò | Nhiệm vụ chính |
| :--- | :--- | :--- |
| **Dương Đức Cường**<br>(Leader / Developer)<br>2A202600794 | **Core Developer & App Integrator** | - Lập trình toàn bộ các backend module cốt lõi trong [chunking.py](file:///e:/VinUni/Day-07-Lab-Data-Foundations-main/Day-07-Lab-Data-Foundations-main/src/chunking.py), [store.py](file:///e:/VinUni/Day-07-Lab-Data-Foundations-main/Day-07-Lab-Data-Foundations-main/src/store.py), và [agent.py](file:///e:/VinUni/Day-07-Lab-Data-Foundations-main/Day-07-Lab-Data-Foundations-main/src/agent.py).<br>- Xây dựng, tối ưu hóa và chạy thử nghiệm ứng dụng Streamlit [streamlit_app.py](file:///e:/VinUni/Day-07-Lab-Data-Foundations-main/Day-07-Lab-Data-Foundations-main/streamlit_app.py).<br>- Chạy unit tests (`pytest`) và sửa lỗi nếu có.<br>- Điều phối việc kiểm duyệt cuối cùng và thực hiện đẩy code lên GitHub. |
| **Đinh Hoàng Nam**<br>2A202600884 | **Data & Metadata Engineer** | - Thu thập, chuẩn bị dữ liệu (các văn bản luật Việt Nam), chuyển đổi file PDF sang Markdown/text sạch.<br>- Thiết kế cấu trúc Metadata Schema (`source`, `category`, `language`, `doc_type`).<br>- Đảm bảo dữ liệu trong thư mục `data/` được định dạng chuẩn xác để chunker hoạt động tốt. |
| **Bùi Hoàng Sơn**<br>2A202600925 | **Theoretical & Mathematical Analyst** | - Trả lời các câu hỏi lý thuyết về Cosine Similarity và Euclidean Distance (Ex 1.1).<br>- Tính toán toán học số lượng chunk và ảnh hưởng của tham số overlap (Ex 1.2).<br>- Dự đoán và kiểm thử độ tương đồng của 5 cặp câu (Ex 3.3). |
| **Ngô Minh Khánh**<br>2A202600953 | **Retrieval Specialist & Benchmarker** | - Thiết kế 5 benchmark queries đa dạng kèm gold answers chi tiết (Ex 3.2).<br>- Thử nghiệm chiến lược chunking riêng biệt (`RecursiveChunker(chunk_size=500)`) với bộ lọc metadata.<br>- Tổng hợp bảng so sánh hiệu quả truy xuất của các chiến lược trong nhóm. |
| **Bùi Như Kiệt**<br>2A202600895 | **QA, Failure & Presentation Specialist** | - Tìm kiếm các failure cases qua các trường hợp stress test truy xuất (Ex 3.5).<br>- Phân tích chi tiết nguyên nhân lỗi (như giới hạn của mock embedding) và đề xuất hướng cải thiện.<br>- Xây dựng kịch bản demo ứng dụng, chuẩn bị nội dung và tài liệu thuyết trình cho nhóm. |
