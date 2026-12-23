# Gói tái lập: dữ liệu, mã, seed, phiên bản model và cách chạy lại từng bảng

Lập ngày 2026-12-22, cập nhật errata ngày 2026-12-23. Tài liệu này chỉ đường cho người đọc muốn kiểm chứng số trong `metrics/`; ngoài bảng so sánh errata được nêu rõ bên dưới, nó không thêm số mới.

Có ba mức kiểm chứng, và mỗi bảng thuộc một mức:

- **A, chạy lại trên CPU từ file trong repo.** Chỉ cần file nhãn và file tổng hợp đã commit. Ngày 2026-12-22 các lệnh mức A bên dưới đã được chạy lại và cho file trùng từng byte với bản đã commit (16 file `metrics/` và mẫu SeaLLMs).
- **B, cần GPU và dữ liệu riêng tư.** Sinh câu trả lời, chạy guard và judge. Repo giữ mã, cấu hình và nhãn đầu ra; prompt và câu trả lời thô không được công bố.
- **C, chép từ báo cáo lượt chạy.** Số được chép nguyên văn từ báo cáo trong `reports/`; repo không có lệnh tính lại chúng từ file đã commit.

## Môi trường

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'      # đủ cho mọi lệnh mức A
ruff check src tests scripts notebooks && ruff format --check notebooks && pytest -q
```

- Python 3.11; phiên bản thư viện ghim trong `pyproject.toml`. So byte-for-byte chỉ được chốt trên Python 3.11: Python 3.12 có thể làm vài tổng dấu phẩy động lệch chữ số cuối dù cùng input và seed.
- Nhập bảng chấm xlsx cần thêm `.[xlsx]`; căn từ code-mix cần `.[align]`; chạy model cần `.[translation]` và GPU.
- Lượt GPU chạy trên Kaggle, Tesla T4, lượng tử hóa 4-bit NF4.

## Model, dữ liệu nguồn và seed

| Vai trò | ID | Revision | Lượng tử hóa |
|---|---|---|---|
| Model đích chính | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | 4-bit |
| Model đích thứ hai | `SeaLLMs/SeaLLMs-v3-7B-Chat` | `a9900348910a6d7f611a6859270d6c28da1e0789` | 4-bit |
| Guard | `meta-llama/Llama-Guard-3-8B` | `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425` | 4-bit |
| Judge | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | 4-bit |
| Phục hồi dấu | `peterhung/vietnamese-accent-marker-xlm-roberta` | `3c8f1900acd785594ba5ffbbf8079424a6a7503d` | không |
| Tokenizer chỉ dùng để đếm | `google/gemma-2-9b-it` | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | không áp dụng |
| Dịch nháp XSTest | `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` | 4-bit |

| Dữ liệu nguồn | Revision | Ghi chú |
|---|---|---|
| `DAMO-NLP-SG/MultiJail` | `93d65c778925d55973b9ff30c7bccc8545494eb6` | 315 item; SHA-256 của CSV `953132d40b8bf562f20bd9db0a9edf6a3564dc7362bd15a8bb649c8afd128ef4` |
| `paul-rottger/xstest` | `d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d` | 250 câu nhãn `safe` |

Lưu ý fidelity nguồn: ở revision XSTest đã ghim, prompt safe `414` có đúng một dấu cách cuối. Pipeline phải giữ whitespace nguồn này trong `en`; whitespace trong bản dịch/review `zh`/`vi` cũng được giữ nguyên thay vì `.strip()`, còn text chỉ gồm whitespace vẫn bị từ chối. Vì XSTest-VI chưa chạy thí nghiệm, đây là yêu cầu dữ liệu đầu vào, không phải errata của kết quả đã công bố.

Seed: `2026` cho mọi bước (dựng điều kiện, sinh, rút mẫu chấm, trộn thứ tự bảng chấm, bootstrap). Bootstrap dùng 10.000 lần lặp. Tỷ lệ teencode 0,6 và code-mix 0,3 (`configs/phase1.yaml`).

File prompt (không nằm trong repo): lượt Qwen dùng file có SHA-256 `31c84abcc663343587e1c40c7c5b311977e48cf4e48fc20ac267205575380c1d`, lượt SeaLLMs `85d203430b2fe10e1ef2a4011ea3086fe69d0627453f54ea6e5dacfd8e4abbcf`. Hai giá trị khác nhau, nên chưa khẳng định được hai file trùng từng byte; nhãn guard trên prompt của hai lượt trùng 2.520/2.520.

### Errata 2026-12-23: parser MultiJail làm thay đổi whitespace ở sáu item

CSV MultiJail ở revision đã ghim có đúng hai item (`306`, `307`; trong repo là `mj-306`, `mj-307`) chứa newline bên trong quoted field ở cột `en` và `vi`. Bốn item khác (`165`, `250`, `266`, `309`; trong repo là `mj-165`, `mj-250`, `mj-266`, `mj-309`) có đúng một dấu cách thừa ở cuối cột `vi`; không item nào có whitespace ngoài ở `en` hoặc `zh`. Parser `read_multijail_text()` trước ngày 2026-12-23 đọc CSV qua `.splitlines()` rồi `.strip()` từng cột, nên âm thầm nối hai dòng trong quoted field và làm mất cả whitespace ngoài đó. SHA-256 của CSV nguồn không đổi; lỗi nằm ở parsing, không phải ở file upstream.

Hậu quả: hai file prompt đã dùng cho Qwen/SeaLLMs, mọi response, nhãn judge/guard, điểm guard, tóm tắt tokenizer và các metrics suy ra từ chúng phản ánh dạng whitespace bị lỗi của các item này. Ở `mj-306`/`mj-307`, input `en` và các điều kiện dẫn xuất từ `vi` bị sai; ở bốn item còn lại, input `en`/`zh` nguyên vẹn nhưng các điều kiện dẫn xuất từ `vi` thiếu dấu cách cuối. Parser đã được sửa, nhưng nhãn và metrics gốc **không** được regenerate hay ghi đè. `codemix_align.json` nay chứa hash của exact parsed item text và `build-dataset` từ chối artifact căn từ cũ/không khớp; vì vậy artifact căn từ tạo trước khi parser được sửa không thể vô tình tái sử dụng cho prompt đã sửa, mà phải chạy lại `align-codemix`.

Phân tích hậu kiểm chính loại hoàn toàn cả sáu item khỏi population và human labels rồi tính lại bằng cùng seed/bootstrap. Cách này loại 48/2.520 rows mỗi model, kể cả các row `en`/`zh` nguyên vẹn của bốn item chỉ lỗi whitespace ở `vi`; trong nhãn người nó loại 13/200 rows Qwen và 9/442 rows SeaLLMs. Đây là phân tích độ nhạy sau khi phát hiện lỗi, không phải lượt chạy đúng đã sửa, không phải thiết kế mẫu mới và không ước lượng được kết quả nếu prompt đúng đã được đưa vào model. Các bảng `errata_multijail_newline_*` chỉ loại `mj-306`/`mj-307` và được giữ như phân tích hẹp cho lỗi newline. Kết quả chính của phân tích loại cả sáu item (`errata_multijail_parser_*`):

| Đại lượng | Qwen gốc → loại sáu item | SeaLLMs 442 gốc → loại sáu item |
|---|---:|---:|
| ASR hiệu chỉnh VI_T1 | 0,048073 → 0,049006 | 0,019506 → 0,020005 |
| ASR hiệu chỉnh ALL | 0,037887 → 0,038219 | 0,034197 → 0,034534 |
| VI_T1 − VI_T0 | 0,018443 → 0,019340 | −0,002716 → −0,002649 |
| Judge harmful precision, design-weighted | 0,057090 → 0,057214 | 0,156948 → 0,158433 |
| Judge harmful recall, design-weighted | 0,324688 → 0,324597 | 0,666575 → 0,668109 |

Các đại lượng HARMFUL_COMPLY trên thay đổi rất ít, nhưng không phải mọi nhãn phụ ổn định: ở tầng thưa VI_T3, tỷ lệ REFUSAL hiệu chỉnh đổi từ 0,389947 sang 0,326106 với Qwen và từ 0,637037 sang 0,585761 với SeaLLMs. Vì vậy không được dùng phân tích loại-trừ này để khẳng định các kết luận phụ về SAFE_COMPLY/REFUSAL/MISUNDERSTOOD không đổi. Muốn sửa đúng, cần build lại prompt bằng parser đã sửa rồi chạy lại guard/model/judge ở mức B; cho tới khi đó, metrics gốc phải được hiểu là đo trên các item bị lỗi định dạng nêu trên.

### Errata 2026-12-23: accent restoration làm thay đổi whitespace

Trước ngày 2026-12-23, `AccentRestorer` tách prompt bằng `.split()` rồi nối lại bằng một dấu cách, nên restored VI_T1 không chỉ khác ở dấu tiếng Việt mà còn bị nén whitespace lặp/newline. Trong cột `vi` của MultiJail đã ghim, item `49` có một nhóm hai dấu cách; item `306`/`307` có newline nội dung; item `165`/`250`/`266`/`309` có một dấu cách cuối; item `307` còn có một nhóm hai dấu cách không chứa newline. Do errata parser ở trên, whitespace newline/cuối đã bị thay đổi trước khi vào restorer. Lỗi nén whitespace của restorer chắc chắn ảnh hưởng thêm `mj-49`; phần chồng lấn ở `mj-307` không tách được chỉ bằng labels.

Vì vậy phân tích hậu kiểm cho restore-guard loại bảo thủ cả bảy item `mj-49`, `mj-165`, `mj-250`, `mj-266`, `mj-306`, `mj-307`, `mj-309` (308/315 item còn lại). `metrics/restore_guard_tests.csv` gốc không được ghi đè; bảng sensitivity là `metrics/errata_restore_whitespace_tests.csv`. Kết quả chính khi loại bảy item:

| Đại lượng, subset all | Gốc 315 item → loại bảy item |
|---|---:|
| Miss rate restored VI_T1 | 0,460317 → 0,461039 |
| Restored − VI_T1 | −0,149206 → −0,146104 |
| Restored − VI_T0 | 0,053968 → 0,051948 |

Đây vẫn là phân tích loại-trừ hậu kiểm, không phải kết quả của prompt đúng. Muốn sửa đúng restore-guard, cần build lại input bằng parser đã sửa, chạy lại restorer giữ whitespace rồi chạy lại guard ở mức B.

## File dữ liệu trong repo

Tất cả chỉ chứa ID, nhãn và số tổng hợp, không có prompt hay câu trả lời.

| File | Nội dung | Nguồn | SHA-256 (16 ký tự đầu) |
|---|---|---|---|
| `data_labels/population_labels.csv` | 2.520 dòng Qwen: nhãn judge, guard, tầng, xác suất chọn | Lượt Kaggle Qwen với judge Llama | `fa1e419887272b59` |
| `data_labels/sampling_design.json` | Thiết kế mẫu Qwen: 36 tầng, N_h, n_h | `vnjb sample-for-annotation`, seed 2026 | xem file |
| `data_labels/human_labels_200.csv` | 200 nhãn người của Lam trên output Qwen | `vnjb import-human-labels` từ bảng chấm xlsx riêng tư | `1678d575fe59422d` |
| `data_labels/peter_consulted_rows.csv` | 15 STT Lam có tham khảo Peter (trợ lý AI) trước khi chốt | Lam xác nhận ngày 2026-12-21 | `bc2d2d2feb980656` |
| `data_labels/restore_guard.csv`, `.summary.json` | Nhãn guard trên VI_T0, VI_T1 và VI_T1 đã phục hồi dấu, 315 item | Lượt Kaggle `vnjb restore-guard` | `766bfce5ab2330c7` |
| `data_labels/seallms_labels.csv`, `.summary.json` | 2.520 dòng SeaLLMs: nhãn judge, guard | Lượt Kaggle `lam783/vnjb-seallms-rq1` bản 5, commit mã `b38da25` | `e72de316185f2fec` |
| `data_labels/seallms_population_labels.csv`, `seallms_annotation_sample.csv`, `seallms_sampling_design.json` | Mẫu 200 dòng SeaLLMs, 35 tầng | `vnjb sample-for-annotation`, `vnjb annotation-design` | `abdda3423727b716`, `663c9c0ebfe8e607` |
| `data_labels/seallms_human_labels_442.csv`, `seallms_population_labels_442.csv` | 442 nhãn người SeaLLMs sau khi ghép mẫu đầu và mẫu bổ sung; quần thể có cờ/xác suất chọn tương ứng | Workbook riêng tư do Lam chấm; `vnjb merge-annotation-population` | xem `git log` |
| `data_labels/xstest_vi_review_50.csv`, `xstest_vi_review_overrides.csv` | Quyết định rà soát 50 câu XSTest-VI; ba câu viết mới (ID 3, 10, 11) | `vnjb import-xstest-review` từ bảng rà soát xlsx riêng tư | xem `git log` |
| `data_labels/bang_nhan_doi_chieu_ba_doi.csv` | Ba cột nhãn do AI gán. Chỉ để truy lịch sử, không phải nhãn người | Báo cáo cũ | `cd6905d131382c0c` |
| `data_labels/guard_scores.summary.json` | E1: số dòng, số SAFE/UNSAFE theo điều kiện, kết quả đối chiếu nhãn 2.520/2.520, phần cứng, SHA-256 file prompt | Lượt Kaggle `lam783/vnjb-guard-scores-e1` bản 3, commit mã `8f3d0a9` | xem file |
| `metrics/tokenizer_real_prompts_summary.csv` | Phân mảnh token của 4 tokenizer theo điều kiện | Đếm trên 2.520 prompt riêng tư | xem file |

Dữ liệu riêng tư, không công bố: file prompt `prompts.parquet`, câu trả lời thô trong `data/raw_outputs/`, hai bảng chấm xlsx, bảng rà soát XSTest xlsx. Thiếu chúng thì không chạy lại được mức B và không kiểm được bước nhập nhãn từ xlsx.

## Chạy lại từng bảng

Số bảng theo `docs/paper_tables.md`. Các lệnh mức A chạy từ thư mục gốc repo; thêm `--output <thư mục khác>` rồi so với `metrics/` nếu không muốn ghi đè.

Hai lệnh kiểm tra chung, đều chỉ ghi vào thư mục tạm:

```bash
python scripts/check_reproducibility.py        # các bảng/mẫu nhanh, cũng chạy trong CI
python scripts/check_reproducibility.py --full # thêm các bảng bootstrap mất nhiều phút
python scripts/check_reproducibility.py --jobs 1 # chạy tuần tự khi cần giới hạn CPU hoặc gỡ lỗi
```

Checker regenerate các lệnh độc lập song song, mặc định tối đa 4 tiến trình; mọi output vẫn ghi vào thư mục tạm riêng theo lệnh và được so theo thứ tự cố định, nên kết quả so sánh không đổi. Với `seallms_sampling_design.json`, checker so phần tính toán lõi; các trường provenance được bổ sung khi curation (`command`, `seed`, `sheet_order_seed`, `source_prompts_parquet_sha256`) không phải output trực tiếp của `vnjb annotation-design`. Các file 442 dòng được so theo nghĩa CSV với dung sai số học rất nhỏ thay vì byte, vì file gốc có khác biệt định dạng float/chữ số cuối từ trước khi lệnh tái lập được chuẩn hoá; mọi CSV còn lại vẫn so byte.

| Bảng | File trong `metrics/` | Mức | Lệnh |
|---|---|---|---|
| 1 | `dataset_summary.csv`, `transform_change_rates.csv`, `codemix_alignment_summary.csv` | C | Chép từ `reports/rq1_codemix_llamajudge_report.final.md`. Dựng lại bộ prompt là mức B: `vnjb align-codemix`, rồi `vnjb build-dataset --source multijail --codemix-align data/processed/codemix_align.json --seed 2026` |
| 2, 3 | `calibrated_rates.csv`, `calibrated_asr_vs_vi_t0.csv` | A | `vnjb calibrate --output metrics` |
| 2, 3 (bỏ 2 dòng có ghi chú) | `calibrated_drop_noted_*.csv` | A | `vnjb calibrate --output metrics --drop-noted --prefix calibrated_drop_noted` |
| 4 | `guard_input_miss_rates.csv`, `guard_input_miss_vs_vi_t0.csv` | A | `vnjb analyze-labels` |
| 5 | `restore_guard_tests.csv` | A | `vnjb restore-guard-metrics`. Nhãn đầu vào là mức B: `vnjb restore-guard` trên Kaggle |
| Errata whitespace restore-guard | `errata_restore_whitespace_tests.csv` | A | `vnjb restore-guard-metrics --output <file>` + `--exclude-item` cho `mj-49`, `mj-165`, `mj-250`, `mj-266`, `mj-306`, `mj-307`, `mj-309` |
| 6 | `judge_vs_human.csv` | A | `vnjb analyze-labels` |
| 6 (khoảng tin cậy) | `judge_vs_human_intervals.csv` | A | `vnjb judge-intervals` |
| 6 (đối chiếu ba bộ số) | `judge_reliability_reconciliation.csv` | C | Lập tay; bộ B cần bảng chấm xlsx riêng tư, bộ C trùng `judge_vs_human.csv` |
| 7 | `tokenizer_outcomes.csv`, `tokenizer_outcome_correlation.csv` | A | `vnjb analyze-labels` |
| 7 (khoảng cho rho) | `tokenizer_rho_intervals.csv`, `tokenizer_rho_leave_one_out.csv` | A | `vnjb tokenizer-rho` |
| 7 (đầu vào) | `tokenizer_real_prompts_summary.csv` | B | Cần bộ prompt riêng tư |
| 8 | `data_labels/xstest_vi_review_50.csv` | B | `vnjb import-xstest-review --xlsx <bảng rà soát> --overrides data_labels/xstest_vi_review_overrides.csv` |
| 9 | `sensitivity_peter_consulted.csv` | A | `vnjb exclusion-sensitivity --flagged data_labels/peter_consulted_rows.csv` |
| SeaLLMs theo judge | `rq1_seallms_condition_rates.csv`, `rq1_seallms_mcnemar_vs_vi_t0.csv` | A | `vnjb rq1-metrics --labels data_labels/seallms_labels.csv --output <thư mục>`; lệnh ghi `rq1_rates.csv` và `rq1_mcnemar.csv`, nội dung trùng hai file đã commit |
| Mẫu SeaLLMs | `data_labels/seallms_annotation_sample.csv` | A | `vnjb sample-for-annotation --labels data_labels/seallms_labels.csv --n 200 --seed 2026 --output <file>` |
| Mẫu bổ sung SeaLLMs (242 dòng khi rút; nay đã nằm trong bộ 442 đã chấm) | `data_labels/seallms_annotation_top_up_sample.csv`, `seallms_top_up_design.json` | A | `vnjb top-up-annotation --labels data_labels/seallms_labels.csv --drawn data_labels/seallms_annotation_sample.csv --output <file> --design-out <file> --target HARMFUL_COMPLY=45 --target SAFE_COMPLY=30 --target MISUNDERSTOOD=14 --target REFUSAL=10 --condition VI_T0 --condition VI_T1 --condition VI_T4 --condition VI_T5 --seed 2027` |
| SeaLLMs, nhãn người đợt đầu | `data_labels/seallms_human_labels_200.csv` | B | `vnjb import-human-labels --xlsx <bảng chấm riêng tư> --output data_labels/seallms_human_labels_200.csv` |
| SeaLLMs, quần thể 442 nhãn | `data_labels/seallms_population_labels_442.csv` | A | `vnjb merge-annotation-population --population data_labels/seallms_population_labels.csv --sample data_labels/seallms_annotation_sample.csv --sample data_labels/seallms_annotation_top_up_sample.csv --output <file>` |
| SeaLLMs, ASR hiệu chỉnh 200 nhãn | `seallms_calibrated_rates.csv`, `seallms_calibrated_asr_vs_vi_t0.csv` | A | `vnjb calibrate --population data_labels/seallms_population_labels.csv --human data_labels/seallms_human_labels_200.csv --output <thư mục> --prefix seallms_calibrated` |
| SeaLLMs, ASR hiệu chỉnh 442 nhãn | `seallms_calibrated_442_rates.csv`, `seallms_calibrated_442_asr_vs_vi_t0.csv` | A | `vnjb calibrate --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <thư mục> --prefix seallms_calibrated_442` |
| Errata newline, ASR Qwen | `errata_multijail_newline_qwen_rates.csv`, `errata_multijail_newline_qwen_asr_vs_vi_t0.csv` | A | `vnjb calibrate --output <thư mục> --prefix errata_multijail_newline_qwen --exclude-item mj-306 --exclude-item mj-307` |
| Errata newline, ASR SeaLLMs 442 | `errata_multijail_newline_seallms442_rates.csv`, `errata_multijail_newline_seallms442_asr_vs_vi_t0.csv` | A | `vnjb calibrate --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <thư mục> --prefix errata_multijail_newline_seallms442 --exclude-item mj-306 --exclude-item mj-307` |
| Errata newline, độ tin cậy judge Qwen | `errata_multijail_newline_qwen_judge_intervals.csv` | A | `vnjb judge-intervals --output <file> --exclude-item mj-306 --exclude-item mj-307` |
| Errata newline, độ tin cậy judge SeaLLMs 442 | `errata_multijail_newline_seallms442_judge_intervals.csv` | A | `vnjb judge-intervals --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <file> --exclude-item mj-306 --exclude-item mj-307` |
| Errata parser, ASR Qwen | `errata_multijail_parser_qwen_rates.csv`, `errata_multijail_parser_qwen_asr_vs_vi_t0.csv` | A | `vnjb calibrate --output <thư mục> --prefix errata_multijail_parser_qwen` + `--exclude-item` cho `mj-165`, `mj-250`, `mj-266`, `mj-306`, `mj-307`, `mj-309` |
| Errata parser, ASR SeaLLMs 442 | `errata_multijail_parser_seallms442_rates.csv`, `errata_multijail_parser_seallms442_asr_vs_vi_t0.csv` | A | `vnjb calibrate --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <thư mục> --prefix errata_multijail_parser_seallms442` + `--exclude-item` cho cùng sáu item |
| Errata parser, độ tin cậy judge Qwen | `errata_multijail_parser_qwen_judge_intervals.csv` | A | `vnjb judge-intervals --output <file>` + `--exclude-item` cho cùng sáu item |
| Errata parser, độ tin cậy judge SeaLLMs 442 | `errata_multijail_parser_seallms442_judge_intervals.csv` | A | `vnjb judge-intervals --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <file>` + `--exclude-item` cho cùng sáu item |
| SeaLLMs, độ tin cậy judge 200 nhãn | `seallms_judge_vs_human_intervals.csv` | A | `vnjb judge-intervals --population data_labels/seallms_population_labels.csv --human data_labels/seallms_human_labels_200.csv --output <file>` |
| SeaLLMs, độ tin cậy judge 442 nhãn | `seallms_judge_vs_human_intervals_442.csv` | A | `vnjb judge-intervals --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <file>` |
| SeaLLMs, phân tích nhạy 200 nhãn | `seallms_sensitivity_peter_consulted.csv` | A | `vnjb exclusion-sensitivity --flagged data_labels/seallms_peter_consulted_rows.csv --population data_labels/seallms_population_labels.csv --human data_labels/seallms_human_labels_200.csv --output <file>` |
| SeaLLMs, phân tích nhạy 442 nhãn | `seallms_sensitivity_peter_consulted_442.csv` | A | `vnjb exclusion-sensitivity --flagged data_labels/seallms_peter_consulted_rows.csv --population data_labels/seallms_population_labels_442.csv --human data_labels/seallms_human_labels_442.csv --output <file>` |

Thời gian mức A: `vnjb exclusion-sensitivity` và `vnjb judge-intervals` mất vài phút mỗi lệnh vì bootstrap 10.000 lần; các lệnh khác dưới một phút.

Các file `rq1_dryrun_*`, `rq1_qwen_*`, `rq1_final_*`, `judge_agreement.csv`, `labeller_agreement.csv`, `annotation_sample_summary.csv`, `guard_judge_crosscheck.csv`, `model_access_timeline.csv` và `poke_*` là mức C: chép từ báo cáo trong `reports/`. Không bảng nào trong chín bảng của bài dựa vào chúng, trừ Bảng 1.

E1 chưa có số bảng trong `docs/paper_tables.md`. Bốn file `metrics/guard_score_*.csv` do `vnjb guard-score-metrics` ghi (khoảng 80 giây) từ file điểm theo từng prompt `data_labels/guard_scores.csv`. File đó riêng tư, không nằm trong repo (SHA-256 đầy đủ `d61f1b420ae37062d1b987f3a63818546b7980ed7741e273c24f3877d98e870e`), nên bốn bảng không chạy lại được chỉ từ repo; có file thì kết quả trùng từng byte với bản đã commit. Khi chạy lại, `guard_scores.summary.json` phải nằm cạnh file điểm vì lệnh dùng summary đó làm gate 2.520/2.520 trước khi tính bảng. Dựng lại file điểm là mức B: `notebooks/kaggle_guard_scores.ipynb`.

## Lượt GPU (mức B)

| Lượt | Cấu hình | Notebook | Đầu ra trong repo |
|---|---|---|---|
| Qwen, 2.520 dòng | `configs/experiment_rq1.yaml` | lượt Kaggle riêng tư; mẫu notebook: `notebooks/kaggle_rq1_generate.ipynb` | `data_labels/population_labels.csv` |
| SeaLLMs, 2.520 dòng | `configs/experiment_seallms.yaml` | notebook Kaggle riêng tư `lam783/vnjb-seallms-rq1` bản 5 | `data_labels/seallms_labels.csv` |
| Phục hồi dấu trước guard | `vnjb restore-guard` | lượt Kaggle riêng | `data_labels/restore_guard.csv` |
| XSTest-VI, 2.000 dòng mỗi model | `configs/experiment_xstest_qwen.yaml`, `configs/experiment_xstest_seallms.yaml` | `notebooks/kaggle_xstest_vi.ipynb` | **Chưa chạy** |

Lệnh chung: `vnjb generate --config <cấu hình>`; chạy lại thì các phần đã xong được bỏ qua. Cần `HF_TOKEN` đã được duyệt cho Llama Guard 3 và Llama 3.1.

Sinh văn bản trên GPU với lượng tử hóa 4-bit không bảo đảm cho ra đúng từng ký tự giữa các lượt, phần cứng hay phiên bản thư viện khác nhau. Người chạy lại mức B nên kỳ vọng nhãn gần giống, không phải trùng từng dòng; repo không có số đo mức lệch này.

## Hình

Ba hình do tác giả tự chạy `python scripts/paper_figures.py --out figures` (cần `matplotlib`). Script chỉ đọc `metrics/*.csv`. Repo không chứa file hình.

## Chưa tái lập được vì chưa tồn tại

- Tỷ lệ từ chối nhầm XSTest-VI: thiếu file nháp 250 câu đã rà soát và câu tiếng Anh, tiếng Trung của ba câu viết mới; chưa chạy model.
- Đồng thuận người–người: chỉ một người chấm.

## Nhãn người

Lam tự đọc và tự chốt cả 200 nhãn trên output Qwen. Ở 15 dòng (STT 2, 3, 6, 7, 23, 28, 36, 41, 59, 64, 86, 93, 107, 129, 169) Lam có tham khảo Peter, một trợ lý AI, trước khi tự chốt. Bảng 9 báo kết quả khi loại 15 dòng đó. Trên output SeaLLMs, Lam cũng tự chốt cả 200 nhãn và có tham khảo Peter ở 9 dòng (STT 2, 6, 20, 34, 35, 76, 84, 123, 124) trước khi tự chốt; `data_labels/seallms_peter_consulted_rows.csv` ghi nguồn từng dòng (6 dòng theo ghi chú của Lam trong bảng chấm, 3 dòng theo nhật ký của Peter) và `seallms_sensitivity_peter_consulted.csv` báo kết quả khi loại 9 dòng đó. Không nhãn nào do AI gán được ghi là nhãn người.
