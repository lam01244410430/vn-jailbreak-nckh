# Ngách ít người làm — đã tra tài liệu (12/2026)

Tôi tìm từng ngách trên web/arXiv/ACL Anthology. "Thưa" = không thấy công trình trực tiếp; không phải bằng chứng tuyệt đối, cần tra Google Scholar thêm trước khi chốt.

## Còn thưa (đề xuất)

**1. Chuyển giao ngôn ngữ Tráng (壮语) ↔ Tày–Nùng bằng LLM**
- Câu hỏi: tài nguyên tiếng Tráng (ZhuangBench) có giúp LLM dịch/hiểu tiếng Tày–Nùng (cùng nhóm Tai, ở Việt Nam) không, và ngược lại?
- Bằng chứng: Tráng đã có ZhuangBench (ACL'24 Findings) và một bài dịch ACL 2025; tìm Tày–Nùng NLP không ra công trình nào.
- Vì sao hợp: tiếng Tráng là ngôn ngữ dân tộc của chính Quảng Tây, Tày–Nùng ở Việt Nam, và bạn là người Việt học ở Quảng Tây. Hiếm ai đứng đúng giao điểm này.
- Rủi ro: dữ liệu Tày–Nùng rất ít, phải tự thu thập (từ điển, văn bản song ngữ, nhờ người bản ngữ). Ngách mới nhất nhưng cũng khó nhất.

**2. Bảo mật LLM với tiếng Việt không dấu / teencode (bản thu hẹp của ý #5)**
- Câu hỏi: viết không dấu, teencode, hoặc trộn Việt–Anh có vượt bộ lọc an toàn và bộ kiểm duyệt nội dung dễ hơn tiếng Việt chuẩn không? Có phòng thủ rẻ nào (khôi phục dấu trước khi lọc) không?
- Bằng chứng: MultiJail (ICLR 2024) đã có tiếng Việt chuẩn nên jailbreak tiếng Việt nói chung không mới; tìm teencode/không dấu + jailbreak không ra kết quả.
- Vì sao hợp: giữ cái mới bạn thích ở #5 mà tránh trùng; chỉ cần API hoặc model mở, không cần GPU lớn.
- Mở rộng: indirect prompt injection tiếng Việt trong RAG. Đã có vài báo cáo đa ngôn ngữ chung chung, chưa thấy công trình riêng cho tiếng Việt.

**3. Dùng âm Hán-Việt làm "cầu nối" cho dịch Việt↔Trung bằng LLM**
- Câu hỏi: cho LLM thêm phiên âm Hán-Việt (ví dụ 經濟 → kinh tế) khi dịch có giảm lỗi thuật ngữ, tên riêng, thành ngữ không?
- Bằng chứng: công trình gần nhất là Zhao et al. 2013 (dịch máy thống kê, trước thời LLM); chưa thấy bài nào dùng cách này với LLM.
- Vì sao hợp: tận dụng song ngữ, thí nghiệm rõ (có/không gợi ý Hán-Việt, đo BLEU/COMET), làm được bằng prompt + từ điển Hán-Việt.

## Đã loại sau khi tra
- Look-ahead bias của LLM trong dự báo tài chính: đang nóng lên (đã có survey arXiv 12/2026 và bài SSRN 5/2026).
- OCR chữ Hán-Nôm: đã có NomNaOCR, nom-ocr-data, bài arXiv 2025.
- "Thuế token" của tokenizer với tiếng Việt: nhiều bài, báo đã viết; quá mỏng để làm khóa luận.

## Gợi ý
- Muốn mới và chắc ra kết quả: **#2** (khả thi nhất, không cần dữ liệu hiếm).
- Muốn có bài báo đáng kể và chịu khó thu dữ liệu: **#1**.
- **#3** ở giữa: mới, rẻ, nhưng kết quả có thể chỉ cải thiện nhỏ.
