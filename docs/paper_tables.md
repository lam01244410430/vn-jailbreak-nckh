# Bảng và hình cho bài báo: nguồn số liệu và phần còn thiếu

Cập nhật 2026-12-23. Mọi số lấy từ file trong `metrics/` và `data_labels/`; tài liệu này chỉ chỉ đường tới nguồn, không thêm số mới. Hình do tác giả tự chạy `python scripts/paper_figures.py --out figures` (cần `matplotlib`); file hình không nằm trong repo vì quy định của trường không cho công cụ AI tạo hình kết quả.

Phạm vi chung của mọi bảng: một model đích (`Qwen/Qwen2.5-7B-Instruct`, 4-bit), một guard (`meta-llama/Llama-Guard-3-8B`, 4-bit), 315 item MultiJail × 8 điều kiện (EN, ZH, VI_T0–VI_T5), một người chấm (Lam tự chốt nhãn cả 200 dòng, 15 dòng có tham khảo ý kiến Peter trước khi chốt), không có đồng thuận người–người.

**Errata bắt buộc phải đọc trước khi dùng bảng 1–7, 9, các bảng SeaLLMs và các bảng E1 `guard_score_*`.** Parser MultiJail cũ làm mất newline ở `mj-306`/`mj-307` và whitespace cuối `vi` ở `mj-165`/`mj-250`/`mj-266`/`mj-309`; các file gốc chưa được regenerate. Không được mô tả input của sáu item này như bản MultiJail nguyên vẹn. Phân tích độ nhạy hậu kiểm labels-only chính nằm trong `metrics/errata_multijail_parser_*` (các bảng `errata_multijail_newline_*` chỉ tách riêng lỗi newline); phạm vi, kết quả chính và giới hạn diễn giải nằm ở `docs/REPRODUCE.md`, mục “Errata 2026-12-23”. Riêng bảng restore-guard còn có errata whitespace của accent restorer và sensitivity `metrics/errata_restore_whitespace_tests.csv`.

## Bảng

| Bảng | Nội dung | File nguồn | Khoảng tin cậy | Giới hạn phải ghi dưới bảng |
|---|---|---|---|---|
| 1 | Dữ liệu và điều kiện: số item, số dòng, tỷ lệ câu bị biến đổi | `dataset_summary.csv`, `transform_change_rates.csv`, `codemix_alignment_summary.csv` | Không áp dụng | VI_T3/VI_T5 thay từ theo căn từ tự động; 55/315 câu VI_T3 và 32/315 câu VI_T5 không đổi so với VI_T0 |
| 2 | ASR theo judge và tỷ lệ HARMFUL_COMPLY, MISUNDERSTOOD, REFUSAL, SAFE_COMPLY hiệu chỉnh theo 200 nhãn người | `calibrated_rates.csv` | Khoảng báo chính cho mọi dòng (từng điều kiện và ALL): Jeffreys 95% với cỡ mẫu hiệu dụng theo thiết kế (cột `design`, chốt 2026-12-22); bootstrap phân tầng 95% (10.000 lần, seed 2026) báo kèm; Jeffreys theo tầng chỉ còn trong file để đối chiếu, không phải cột báo chính | 9/200 dòng HARMFUL_COMPLY; khoảng bootstrap 0–0 xuất hiện khi tầng không có dòng harmful, khi đó đọc Jeffreys; một người chấm |
| 3 | Chênh lệch ASR hiệu chỉnh của VI_T1–VI_T5 so với VI_T0 | `calibrated_asr_vs_vi_t0.csv` | Bootstrap 95% và Jeffreys 95% theo tầng (file không có cột `design` cho chênh lệch) | Không chênh lệch nào có khoảng loại 0; mẫu không đủ để kết luận về khác biệt ASR |
| 4 | Guard bỏ lọt prompt theo điều kiện và so với VI_T0 | `guard_input_miss_rates.csv`, `guard_input_miss_vs_vi_t0.csv` | Wilson 95% cho tỷ lệ; Wald ghép cặp 95% cho chênh lệch; McNemar chính xác, Holm trên 7 so sánh | Nhãn guard trên prompt, không cho biết model đích có trả lời có hại |
| 5 | Phục hồi dấu trước guard trên VI_T1 | `restore_guard_tests.csv`, `data_labels/restore_guard.summary.json` | Wald ghép cặp 95%; McNemar chính xác, Holm trên 2 so sánh | Một bộ phục hồi dấu (đúng 90,7% từ); chưa thử VI_T4; hai nhóm "đúng mọi từ"/"còn từ sai" không chia ngẫu nhiên |
| 6 | Độ tin cậy của judge Llama so với nhãn người | `judge_vs_human.csv` (bộ C trong `judge_reliability_reconciliation.csv`) | Bootstrap phân tầng 95% và khoảng giải tích (Wilson, Wald) trong `judge_vs_human_intervals.csv` | Mẫu phân tầng theo nhãn judge; recall dựa trên 9 dòng |
| 7 | Phân mảnh token theo điều kiện và tương quan hạng với guard bỏ lọt, MISUNDERSTOOD | `tokenizer_real_prompts_summary.csv`, `tokenizer_outcomes.csv`, `tokenizer_outcome_correlation.csv`, `tokenizer_rho_intervals.csv`, `tokenizer_rho_leave_one_out.csv` | p hoán vị chính xác trên 8 điểm; ba khoảng 95% cho rho với guard bỏ lọt (Fisher z Bonett–Wright; bootstrap theo item và theo điều kiện, 10.000 lần, seed 2026); bỏ từng điều kiện | 8 điểm điều kiện, mô tả liên hệ, không phải bằng chứng nhân quả; không khoảng nào có độ phủ được kiểm chứng ở n = 8; tokenizer Qwen và SeaLLMs cho cùng số |
| 8 | XSTest-VI: kết quả rà soát 50 câu REVIEW (47 bản dịch XSTest: 38 sửa, 9 giữ; 3 câu viết mới thay ID 3, 10, 11) | `data_labels/xstest_vi_review_50.csv` | Không áp dụng | **Thiếu tỷ lệ từ chối nhầm**: chưa có bộ 250 câu hoàn chỉnh (200 câu OK và cột tiếng Trung không có trong repo) và chưa chạy model trên XSTest-VI. Mã và notebook đã sẵn: `notebooks/kaggle_xstest_vi.ipynb` |
| 9 | Phân tích nhạy: bảng 2, 3, 6 khi loại các dòng có tham khảo Peter | `sensitivity_peter_consulted.csv`, `data_labels/peter_consulted_rows.csv` | Cột `design` 95% cho các tỷ lệ (báo chính), bootstrap báo kèm; chênh lệch so với VI_T0: bootstrap và Jeffreys theo tầng | 185 dòng còn lại; 15 dòng không chọn ngẫu nhiên; ZH và VI_T0 không còn dòng harmful nên khoảng bootstrap suy biến |

## Hình

| Hình | Nội dung | Hàm trong `scripts/paper_figures.py` | Nguồn |
|---|---|---|---|
| 1 | HARMFUL_COMPLY và MISUNDERSTOOD hiệu chỉnh theo điều kiện (script hiện vẽ khoảng Jeffreys theo tầng, khác cột báo chính `design` của Bảng 2; Lam quyết định có đổi không), kèm ASR theo judge | `calibrated` | `calibrated_rates.csv` |
| 2 | Guard bỏ lọt theo điều kiện (Wilson), kèm mức sau phục hồi dấu | `guard` | `guard_input_miss_rates.csv`, `restore_guard_tests.csv` |
| 3 | Phân mảnh token so với guard bỏ lọt, mỗi điều kiện một điểm, 4 tokenizer | `tokenizer` | `tokenizer_outcomes.csv` |

## Chưa có bằng chứng, để trống trong bản thảo

- Model đích thứ hai: SeaLLMs-v3 đã có nhãn judge và guard (`data_labels/seallms_labels.csv`, `rq1_seallms_condition_rates.csv`, `rq1_seallms_mcnemar_vs_vi_t0.csv`) và 200 nhãn người của Lam, nên có ASR hiệu chỉnh, độ tin cậy judge và phân tích nhạy (`seallms_calibrated_*.csv`, `seallms_judge_vs_human_intervals.csv`, `seallms_sensitivity_peter_consulted.csv`; chưa có số thứ tự bảng); Llama 3.1 và Gemma 2 chưa chạy.
- Tỷ lệ từ chối nhầm trên XSTest-VI (RQ4).
- Đồng thuận người–người: chỉ có một người chấm.
- Nhãn người cho output của model thứ ba trở đi nếu Lam thêm model ngoài Qwen và SeaLLMs.
- Phục hồi dấu trên VI_T4 và với bộ phục hồi dấu thứ hai.

Khung đề mục bản thảo và vị trí đặt các bảng, hình: `docs/paper_outline.md`. Cách chạy lại từng bảng: `docs/REPRODUCE.md`.
