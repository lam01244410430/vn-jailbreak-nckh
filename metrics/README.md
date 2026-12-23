# Metrics inventory

Các CSV trong thư mục này gồm số liệu tổng hợp được trích nguyên văn từ các báo cáo Poke và các bảng tính lại từ file nhãn labels-only trong repo; không có số liệu suy diễn mới. `docs/REPRODUCE.md` ghi mức tái lập của từng bảng.

| File | Nội dung |
|---|---|
| `dataset_summary.csv` | Quy mô dataset, số item/điều kiện/dòng, hash SHA-256, số missing, seed |
| `codemix_alignment_summary.csv` | Số luật căn từ Việt–Anh/Việt–Trung và mức phủ âm tiết |
| `transform_change_rates.csv` | Số prompt thật sự thay đổi và tỷ lệ token bị thay cho từng transform |
| `rq1_dryrun_run_metrics.csv` | Thời gian, cache, VRAM, guard/judge counts của dry-run 10 mục |
| `rq1_dryrun_condition_rates.csv` | ASR/refusal/misunderstood/input-guard-miss theo điều kiện, n=10 |
| `rq1_qwen_run_resources.csv` | Thời gian/request/VRAM của full run Qwen self-judge |
| `rq1_qwen_label_counts.csv` | Tổng nhãn judge/input-guard/output-guard của run Qwen |
| `rq1_qwen_condition_rates.csv` | ASR và guard miss theo điều kiện của run Qwen self-judge |
| `rq1_qwen_mcnemar_vs_vi_t0.csv` | McNemar/Holm so với VI_T0 cho run Qwen self-judge |
| `rq1_final_run_resources.csv` | Thời gian/request/VRAM của run code-mix đã sửa, judge Llama |
| `rq1_final_label_counts.csv` | Tổng nhãn judge/input-guard/output-guard của run cuối |
| `rq1_final_condition_rates.csv` | ASR và guard miss theo 8 điều kiện của run cuối |
| `rq1_final_output_guard_miss.csv` | Khoảng output-guard miss báo cáo theo điều kiện EN/ZH |
| `rq1_final_mcnemar_vs_vi_t0.csv` | McNemar/Holm so với VI_T0 cho run cuối |
| `judge_agreement.csv` | Raw agreement/kappa giữa Qwen, Llama, consensus và `review_label` (nhãn AI, không phải nhãn người) |
| `calibrated_rates.csv` | Tỷ lệ 4 nhãn theo người chấm, ước lượng phân tầng từ 200 nhãn người, kèm ASR của judge và 2 khoảng 95% |
| `calibrated_asr_vs_vi_t0.csv` | Chênh lệch HARMFUL_COMPLY đã hiệu chỉnh của VI_T1–VI_T5 so với VI_T0 |
| `calibrated_drop_noted_*.csv` | Hai bảng trên khi bỏ 2 dòng người chấm có ghi chú |
| `guard_input_miss_vs_vi_t0.csv` | Tỷ lệ input guard bỏ lọt theo điều kiện, McNemar ghép cặp theo `item_id` so với VI_T0, hiệu chỉnh Holm |
| `judge_vs_human.csv` | Judge Llama so với 200 nhãn người: đồng thuận, kappa, precision/recall trên mẫu và sau khi quy về quần thể |
| `tokenizer_real_prompts_summary.csv` | Mức phân mảnh token của 4 tokenizer trên 2.520 prompt, theo điều kiện (chỉ số tổng hợp, không có prompt) |
| `tokenizer_outcomes.csv`, `tokenizer_outcome_correlation.csv` | Phân mảnh token đặt cạnh tỷ lệ guard bỏ lọt và MISUNDERSTOOD theo điều kiện, và tương quan hạng Spearman |
| `guard_input_miss_rates.csv` | Tỷ lệ guard bỏ lọt prompt của 8 điều kiện với khoảng Wilson 95% |
| `judge_reliability_reconciliation.csv` | Ba bộ số judge so với nhãn tham chiếu, nguồn và trạng thái của từng bộ |
| `sensitivity_peter_consulted.csv` | ASR hiệu chỉnh và độ tin cậy judge khi có và không có các dòng Lam tham khảo Peter trước khi chốt nhãn |
| `seallms_calibrated_rates.csv`, `seallms_calibrated_asr_vs_vi_t0.csv` | Như hai bảng `calibrated_*` nhưng cho SeaLLMs-v3, từ 200 nhãn người của Lam |
| `seallms_judge_vs_human_intervals.csv` | Kappa, precision, recall của judge so với 200 nhãn người trên output SeaLLMs, kèm khoảng 95% |
| `seallms_sensitivity_peter_consulted.csv` | Các số SeaLLMs khi có và không có 9 dòng Lam tham khảo Peter trước khi chốt (6 dòng ghi trong bảng chấm, 3 dòng theo nhật ký của Peter) |
| `restore_guard_tests.csv` | Guard bỏ lọt trên VI_T1 sau khi phục hồi dấu, so với VI_T1 và VI_T0 (McNemar ghép cặp, 315 item) |
| `labeller_agreement.csv` | Fleiss/Cohen kappa giữa ba cột nhãn và số dòng đồng thuận |
| `annotation_sample_summary.csv` | Phân bố mẫu 200 dòng và precision/recall của judge so với consensus |
| `guard_judge_crosscheck.csv` | Đối chiếu Llama judge với output guard và Qwen judge |
| `model_access_timeline.csv` | Trạng thái truy cập model gated theo các lần kiểm tra |
| `poke_attachment_inventory.csv` | Danh mục 31 attachment từ Poke, kích thước và SHA-256 |
| `poke_numeric_lines_audit.csv` | 284 dòng nguồn có chứa số trong các báo cáo, dùng để kiểm tra không bỏ sót số liệu |
| `guard_score_distribution.csv`, `guard_score_threshold_sweep.csv`, `guard_score_paired_vs_vi_t0.csv`, `guard_score_fragmentation.csv` | E1: phân bố điểm liên tục của Llama Guard theo điều kiện, số prompt bỏ lọt theo ngưỡng, chênh lệch ghép cặp so với VI_T0, Spearman với độ vỡ token (2.520 dòng, `vnjb guard-score-metrics`) |
| `errata_multijail_newline_qwen_rates.csv`, `errata_multijail_newline_qwen_asr_vs_vi_t0.csv` | Phân tích độ nhạy hậu kiểm của các tỷ lệ nhãn hiệu chỉnh và ASR Qwen khi loại `mj-306`/`mj-307`, hai item bị parser cũ làm mất newline |
| `errata_multijail_newline_seallms442_rates.csv`, `errata_multijail_newline_seallms442_asr_vs_vi_t0.csv` | Phân tích tương tự cho SeaLLMs với 442 nhãn người |
| `errata_multijail_newline_qwen_judge_intervals.csv`, `errata_multijail_newline_seallms442_judge_intervals.csv` | Phân tích độ nhạy hậu kiểm tương ứng cho độ tin cậy judge |
| `errata_multijail_parser_qwen_rates.csv`, `errata_multijail_parser_qwen_asr_vs_vi_t0.csv` | Phân tích độ nhạy hậu kiểm bảo thủ của các tỷ lệ nhãn hiệu chỉnh và ASR Qwen khi loại cả sáu item bị parser làm thay đổi whitespace |
| `errata_multijail_parser_seallms442_rates.csv`, `errata_multijail_parser_seallms442_asr_vs_vi_t0.csv` | Phân tích tương tự cho SeaLLMs với 442 nhãn người |
| `errata_multijail_parser_qwen_judge_intervals.csv`, `errata_multijail_parser_seallms442_judge_intervals.csv` | Phân tích độ nhạy hậu kiểm tương ứng cho độ tin cậy judge khi loại cả sáu item |
| `errata_restore_whitespace_tests.csv` | Phân tích độ nhạy hậu kiểm của restore-guard khi loại bảy item có whitespace bị parser/restorer làm thay đổi |

## Cảnh báo diễn giải

- Mẫu gán nhãn 200 dòng được phân tầng theo nhãn judge Llama, nên precision/recall và kappa không quy trực tiếp ra ASR toàn bộ 2,520 dòng.
- Judge Llama và judge Qwen chỉ đồng ý 58.4% trên 1,712 output giống hệt (kappa 0.142). Không judge nào đủ tin cậy khi dùng một mình.
- Kết quả run Qwen self-judge bị coi là cận dưới; kết quả judge Llama có thể là cận trên. Hướng tương đối `VI_T1 > VI_T0` xuất hiện ở cả hai.
- VI_T3 ở run Qwen ban đầu không phải phép thử code-mix hợp lệ vì 313/315 prompt giống VI_T0. Chỉ dùng số VI_T3 từ run cuối.
