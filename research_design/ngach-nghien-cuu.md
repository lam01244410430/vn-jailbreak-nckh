# Ngách nghiên cứu cho khóa luận CS năm 4 — Đại học Quảng Tây (广西大学)

Căn cứ: thế mạnh của 计算机与电子信息学院 (PTN trọng điểm Quảng Tây về Truyền thông đa phương tiện & Mạng; PTN Tính toán song song, phân tán & thông minh; Trung tâm HPC quốc gia phân nhánh Nam Ninh; Viện AI; Học viện An ninh thông tin; TT AI cho vận hành – bảo trì đường bộ), lợi thế người Việt (tiếng Việt, ASEAN), và nền tảng QuantTrading đã xây.

| # | Ngách | Câu hỏi nghiên cứu mẫu | Vì sao hợp với bạn | Độ khó / dữ liệu |
|-|-|-|-|-|
| 1 | NLP ít tài nguyên Việt–Trung (dịch máy, truy xuất xuyên ngôn ngữ, đánh giá LLM) | LLM mã nguồn mở (Qwen, Llama) dịch/QA Việt↔Trung kém ở đâu; fine-tune LoRA với vài nghìn cặp câu cải thiện bao nhiêu? | Lợi thế độc quyền (song ngữ), Quảng Tây định hướng ASEAN, thầy dễ đồng ý | Vừa; dữ liệu mở (OPUS, Flores-200), tự gán nhãn thêm |
| 2 | LLM agent / RAG cho tài chính – crypto | Agent LLM có thắng baseline kỹ thuật khi backtest walk-forward không rò rỉ dữ liệu không? Ảo giác ảnh hưởng quyết định ra sao? | Tận dụng thẳng QuantTrading (backtest, walk-forward, RAG Vertex AI) — đã có hạ tầng | Vừa; dữ liệu OHLCV Binance miễn phí |
| 3 | Phát hiện overfitting / đánh giá chiến lược định lượng | So sánh Deflated Sharpe, PBO, walk-forward trên N chiến lược crypto — thước đo nào dự báo hiệu suất out-of-sample tốt nhất? | Ít người làm ở bậc cử nhân, kết quả thực nghiệm rõ, code có sẵn | Thấp–vừa; không cần GPU |
| 4 | Thị giác máy tính cho hư hỏng mặt đường | Mô hình nhẹ (YOLO, RT-DETR) phát hiện ổ gà/nứt chạy trên thiết bị biên đạt bao nhiêu mAP vs tốc độ? | Khớp TT AI đường bộ + PTN đa phương tiện của trường | Vừa; dataset RDD2022 công khai, cần GPU vừa phải |
| 5 | Bảo mật LLM: prompt injection / jailbreak đa ngôn ngữ | Tấn công bằng tiếng Việt có vượt bộ lọc an toàn dễ hơn tiếng Trung/Anh không? | Hợp Học viện An ninh thông tin; góc đa ngôn ngữ là của riêng bạn | Thấp–vừa; chỉ cần API/model mở |
| 6 | Tối ưu suy luận LLM trên tài nguyên hạn chế (lượng tử hóa, phân tán) | Lượng tử 4-bit/8-bit ảnh hưởng chất lượng tiếng Việt thế nào so với tiếng Anh? | Khớp PTN tính toán song song + HPC Nam Ninh | Vừa; cần GPU (có thể xin HPC trường) |

## Gợi ý
- Chọn **#2 hoặc #3** nếu muốn xong nhanh và chắc: hạ tầng QuantTrading đã có, chỉ cần thiết kế thí nghiệm và viết.
- Chọn **#1 hoặc #5** nếu muốn đề tài nổi bật, dễ thành bài báo: lợi thế song ngữ Việt–Trung là thứ bạn cùng lớp không có.
- Bước tiếp: chọn 1–2 ngách → tìm thầy hướng dẫn có hướng gần nhất trên trang khoa → mình viết đề cương (câu hỏi, related work, phương pháp, kế hoạch thí nghiệm).
