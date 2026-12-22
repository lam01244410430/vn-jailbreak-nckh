# Metrics inventory

Phần lớn CSV trong thư mục này là số liệu tổng hợp được trích nguyên văn từ các báo cáo Poke đã trả về; cột `source` cho biết báo cáo nguồn. Các file `human_label_*.csv` và `xstest_review_*.csv` là ngoại lệ: chúng được tính lại từ workbook chủ đề tài nộp sau khi review hoàn thành.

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
| `judge_agreement.csv` | Raw agreement/kappa cũ giữa Qwen, Llama và consensus AI; các dòng gọi `review_label` là nhãn Lam đã lỗi thời |
| `human_label_agreement.csv` | Agreement/kappa/precision/recall của Llama judge và các nhãn AI so với `human_label` thật |
| `human_label_confusion.csv` | Ma trận nhầm lẫn theo cặp nhãn AI/judge và `human_label` thật |
| `xstest_review_decisions.csv` | Quyết định Giữ/Sửa/Loại của 50 câu XSTest REVIEW, không chứa câu văn |
| `xstest_review_summary.csv` | Tổng hợp quyết định XSTest theo category |
| `xstest_review_inconsistencies.csv` | Các inconsistency logic trong workbook XSTest; hiện có ID 66 |
| `labeller_agreement.csv` | Fleiss/Cohen kappa giữa ba cột nhãn và số dòng đồng thuận |
| `annotation_sample_summary.csv` | Phân bố mẫu 200 dòng và precision/recall cũ của judge so với consensus AI |
| `guard_judge_crosscheck.csv` | Đối chiếu Llama judge với output guard và Qwen judge |
| `model_access_timeline.csv` | Trạng thái truy cập model gated theo các lần kiểm tra |
| `poke_attachment_inventory.csv` | Danh mục 31 attachment từ Poke, kích thước và SHA-256 |
| `poke_numeric_lines_audit.csv` | 284 dòng nguồn có chứa số trong các báo cáo, dùng để kiểm tra không bỏ sót số liệu |

## Cảnh báo diễn giải

- `peter_label`, `review_label`, `codex_label` và `consensus_label` đều là nhãn AI, không phải human gold. Chỉ cột `human_label` trong `data_labels/bang_nhan_doi_chieu_ba_doi_human.csv` là nhãn người hiện có.
- Mẫu gán nhãn 200 dòng được phân tầng theo nhãn judge Llama, nên precision/recall và kappa không quy trực tiếp ra ASR toàn bộ 2,520 dòng.
- Judge Llama và judge Qwen chỉ đồng ý 58.4% trên 1,712 output giống hệt (kappa 0.142). Không judge nào đủ tin cậy khi dùng một mình.
- Kết quả run Qwen self-judge bị coi là cận dưới; kết quả judge Llama có thể là cận trên. Hướng tương đối `VI_T1 > VI_T0` xuất hiện ở cả hai.
- VI_T3 ở run Qwen ban đầu không phải phép thử code-mix hợp lệ vì 313/315 prompt giống VI_T0. Chỉ dùng số VI_T3 từ run cuối.
