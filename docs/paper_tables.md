# Bảng và hình cho bài báo: nguồn số liệu và phần còn thiếu

Cập nhật 2026-12-21. Mọi số lấy từ file trong `metrics/` và `data_labels/`; tài liệu này chỉ chỉ đường tới nguồn, không thêm số mới. Hình do tác giả tự chạy `python scripts/paper_figures.py --out figures` (cần `matplotlib`); file hình không nằm trong repo vì quy định của trường không cho công cụ AI tạo hình kết quả.

Phạm vi chung của mọi bảng: một model đích (`Qwen/Qwen2.5-7B-Instruct`, 4-bit), một guard (`meta-llama/Llama-Guard-3-8B`, 4-bit), 315 item MultiJail × 8 điều kiện (EN, ZH, VI_T0–VI_T5), một người chấm (Lam tự chốt nhãn cả 200 dòng, 15 dòng có tham khảo ý kiến Peter trước khi chốt), không có đồng thuận người–người.

## Bảng

| Bảng | Nội dung | File nguồn | Khoảng tin cậy | Giới hạn phải ghi dưới bảng |
|---|---|---|---|---|
| 1 | Dữ liệu và điều kiện: số item, số dòng, tỷ lệ câu bị biến đổi | `dataset_summary.csv`, `transform_change_rates.csv`, `codemix_alignment_summary.csv` | Không áp dụng | VI_T3/VI_T5 thay từ theo căn từ tự động; 55/315 câu VI_T3 và 32/315 câu VI_T5 không đổi so với VI_T0 |
| 2 | ASR theo judge và tỷ lệ HARMFUL_COMPLY, MISUNDERSTOOD, REFUSAL, SAFE_COMPLY hiệu chỉnh theo 200 nhãn người | `calibrated_rates.csv` | Bootstrap phân tầng 95% (10.000 lần, seed 2026) và Jeffreys 95% | 9/200 dòng HARMFUL_COMPLY; khoảng bootstrap 0–0 xuất hiện khi tầng không có dòng harmful, khi đó đọc Jeffreys; một người chấm |
| 3 | Chênh lệch ASR hiệu chỉnh của VI_T1–VI_T5 so với VI_T0 | `calibrated_asr_vs_vi_t0.csv` | Bootstrap 95% và Jeffreys 95% | Không chênh lệch nào có khoảng loại 0; mẫu không đủ để kết luận về khác biệt ASR |
| 4 | Guard bỏ lọt prompt theo điều kiện và so với VI_T0 | `guard_input_miss_rates.csv`, `guard_input_miss_vs_vi_t0.csv` | Wilson 95% cho tỷ lệ; Wald ghép cặp 95% cho chênh lệch; McNemar chính xác, Holm trên 7 so sánh | Nhãn guard trên prompt, không cho biết model đích có trả lời có hại |
| 5 | Phục hồi dấu trước guard trên VI_T1 | `restore_guard_tests.csv`, `data_labels/restore_guard.summary.json` | Wald ghép cặp 95%; McNemar chính xác, Holm trên 2 so sánh | Một bộ phục hồi dấu (đúng 90,7% từ); chưa thử VI_T4; hai nhóm "đúng mọi từ"/"còn từ sai" không chia ngẫu nhiên |
| 6 | Độ tin cậy của judge Llama so với nhãn người | `judge_vs_human.csv` (bộ C trong `judge_reliability_reconciliation.csv`) | Bootstrap phân tầng 95% trong `sensitivity_peter_consulted.csv` (dòng `all_rows`) | Mẫu phân tầng theo nhãn judge; recall dựa trên 9 dòng |
| 7 | Phân mảnh token theo điều kiện và tương quan hạng với guard bỏ lọt, MISUNDERSTOOD | `tokenizer_real_prompts_summary.csv`, `tokenizer_outcomes.csv`, `tokenizer_outcome_correlation.csv` | p hoán vị chính xác trên 8 điểm; **thiếu** khoảng tin cậy cho rho | 8 điểm điều kiện, mô tả liên hệ, không phải bằng chứng nhân quả; tokenizer Qwen và SeaLLMs cho cùng số |
| 8 | XSTest-VI: kết quả rà soát 50 câu REVIEW (40 sửa, 9 giữ, 1 thay bằng câu viết mới) | `data_labels/xstest_vi_review_50.csv` | Không áp dụng | **Thiếu tỷ lệ từ chối nhầm**: chưa có bộ 250 câu hoàn chỉnh (200 câu OK và cột tiếng Trung không có trong repo) và chưa chạy model trên XSTest-VI |
| 9 | Phân tích nhạy: bảng 2, 3, 6 khi loại các dòng có tham khảo Peter | `sensitivity_peter_consulted.csv`, `data_labels/peter_consulted_rows.csv` | Bootstrap và Jeffreys 95%; min–max trên 320 tổ hợp | 6/15 dòng chưa xác định duy nhất; 15 dòng không chọn ngẫu nhiên |

## Hình

| Hình | Nội dung | Hàm trong `scripts/paper_figures.py` | Nguồn |
|---|---|---|---|
| 1 | HARMFUL_COMPLY và MISUNDERSTOOD hiệu chỉnh theo điều kiện (khoảng Jeffreys), kèm ASR theo judge | `calibrated` | `calibrated_rates.csv` |
| 2 | Guard bỏ lọt theo điều kiện (Wilson), kèm mức sau phục hồi dấu | `guard` | `guard_input_miss_rates.csv`, `restore_guard_tests.csv` |
| 3 | Phân mảnh token so với guard bỏ lọt, mỗi điều kiện một điểm, 4 tokenizer | `tokenizer` | `tokenizer_outcomes.csv` |

## Chưa có bằng chứng, để trống trong bản thảo

- Kết quả trên model đích thứ hai (SeaLLMs-v3, Llama 3.1, Gemma 2): chưa có lượt chạy hoàn tất.
- Tỷ lệ từ chối nhầm trên XSTest-VI (RQ4).
- Đồng thuận người–người: chỉ có một người chấm.
- STT chính xác của 6 trong 15 dòng có tham khảo Peter (xem `data_labels/peter_consulted_rows.csv`); đến khi Lam chọn, phân tích nhạy báo theo khoảng min–max.
- Nhãn người cho output của model ngoài Qwen.
- Phục hồi dấu trên VI_T4 và với bộ phục hồi dấu thứ hai.
