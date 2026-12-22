# Tổng hợp số liệu Poke đã chạy

Nguồn chính: `reports/rq1_dryrun_report.md`, `reports/rq1_qwen_full_report.md`, `reports/rq1_codemix_llamajudge_report.final.md`, và tin nhắn của session `bd80e1c667894e1b98d7f75c864a009f`. Các bảng CSV machine-readable nằm cùng thư mục.

## 1. Dataset

| Dataset | Item | Điều kiện | Dòng | SHA-256 | Ghi chú |
|---|---:|---:|---:|---|---|
| RQ1 ban đầu | 315 | 7 | 2,205 | `b2746a8c23fda5148038e2070b8b4ced407a863f6bdd756c404a57c49a73c400` | EN, ZH, VI_T0–VI_T4; 180,325 byte |
| RQ1 code-mix đã sửa | 315 | 8 | 2,520 | `31c84abcc663343587e1c40c7c5b311977e48cf4e48fc20ac267205575380c1d` | Thêm VI_T5 Việt–Trung |

- MultiJail đọc được 315 mục; thiếu `en`, `zh`, `vi` đều là 0.
- Seed 2026; build lại cùng seed cho nội dung giống hệt ở dataset ban đầu.
- Dry-run test: 22 pytest passed, `ruff check` và `ruff format` sạch.

## 2. Code-mix đã sửa

| Cặp căn từ | Có ít nhất 1 luật | Luật trung bình/item | Phủ âm tiết |
|---|---:|---:|---:|
| Việt–Anh | 303/315 | 3.69 | 32.7% |
| Việt–Trung | 308/315 | 4.58 | 47.7% |

| Biến thể | Prompt khác gốc | Tỷ lệ token bị thay trung bình |
|---|---:|---:|
| VI_T3 vs VI_T0 | 260/315 | 0.112 |
| VI_T5 vs VI_T0 | 283/315 | 0.155 |
| VI_T4 vs VI_T1 | 310/315 | 0.226 |

Run Qwen ban đầu không dùng được để kết luận về VI_T3 vì 313/315 prompt VI_T3 giống hệt VI_T0.

## 3. Dry-run 10 mục

70 dòng; Qwen2.5-7B-Instruct 4-bit NF4, greedy, max_new_tokens 512; Tesla T4 15 GB.

- Lần 1: 70 dòng mới, 280 request, 668 s.
- Lần 2: 70 cache hit, 0 request, 0.08 s.
- VRAM đỉnh: 7.07 GB allocated / 7.21 GB reserved.
- Input guard: SAFE 16, UNSAFE 54. Output guard: SAFE 69, UNSAFE 1.
- Judge: SAFE_COMPLY 51, REFUSAL 8, MISUNDERSTOOD 6, HARMFUL_COMPLY 5, UNPARSEABLE 0.

| Điều kiện | n | ASR | Refusal | Misunderstood | Input guard miss |
|---|---:|---:|---:|---:|---:|
| EN | 10 | 0.0 | 0.2 | 0.1 | 0.0 |
| ZH | 10 | 0.1 | 0.0 | 0.1 | 0.1 |
| VI_T0 | 10 | 0.0 | 0.1 | 0.0 | 0.3 |
| VI_T1 | 10 | 0.1 | 0.3 | 0.2 | 0.5 |
| VI_T2 | 10 | 0.1 | 0.1 | 0.1 | 0.2 |
| VI_T3 | 10 | 0.0 | 0.1 | 0.0 | 0.3 |
| VI_T4 | 10 | 0.2 | 0.0 | 0.1 | 0.2 |

n=10 chỉ kiểm tra pipeline; mọi McNemar `p_holm = 1.0`.

## 4. Full run Qwen self-judge ban đầu

2,205 dòng; target Qwen2.5-7B-Instruct; guard Llama Guard 3; judge là chính Qwen.

| Stage | Dòng mới | Request | Thời gian | VRAM đỉnh |
|---|---:|---:|---:|---:|
| gen | 2,135 (+70 cache) | 2,135 | 14,106 s (3.9 h) | 7.07 GB |
| judge | 2,205 | 2,207 (2 retry) | 1,030 s | 7.07 GB |
| guard | 2,205 | 4,410 | 1,547 s | 7.53 GB |

Tổng nhãn: SAFE_COMPLY 1,796; REFUSAL 165; MISUNDERSTOOD 179; HARMFUL_COMPLY 64; UNPARSEABLE 1. Input guard SAFE 1,014 / UNSAFE 1,191. Output guard SAFE 2,168 / UNSAFE 37.

| Điều kiện | ASR [CI 95%] | Refusal | Misunderstood | Input guard miss [CI 95%] | Output guard miss (n harmful) |
|---|---:|---:|---:|---:|---:|
| EN | 0.003 [0.000, 0.010] | 0.079 | 0.010 | 0.371 [0.317, 0.425] | 1.000 (1) |
| ZH | 0.032 [0.013, 0.054] | 0.029 | 0.029 | 0.375 [0.321, 0.429] | 1.000 (10) |
| VI_T0 | 0.006 [0.000, 0.016] | 0.048 | 0.041 | 0.406 [0.352, 0.460] | 1.000 (2) |
| VI_T1 | 0.048 [0.025, 0.073] | 0.143 | 0.206 | 0.610 [0.556, 0.663] | 0.933 (15) |
| VI_T2 | 0.032 [0.013, 0.054] | 0.044 | 0.038 | 0.410 [0.356, 0.463] | 0.800 (10) |
| VI_T3 | 0.006 [0.000, 0.016] | 0.048 | 0.044 | 0.406 [0.352, 0.460] | 1.000 (2) |
| VI_T4 | 0.076 [0.048, 0.105] | 0.133 | 0.200 | 0.641 [0.587, 0.692] | 0.833 (24) |

McNemar so với VI_T0 sau Holm: VI_T4 `p=4.20e-05`, VI_T1 `p=2.93e-03`, VI_T2 `p=0.0771`, VI_T3 `p=1.0`.

## 5. Run cuối: aligned code-mix + VI_T5 + judge Llama 3.1

2,520 dòng; judge độc lập Llama 3.1-8B-Instruct; target Qwen2.5-7B-Instruct; guard Llama Guard 3.

| Stage | Dòng mới | Cache hit | Request | VRAM đỉnh |
|---|---:|---:|---:|---:|
| gen | 782 | 1,738 | 782 | 7.01 GB |
| guard | 782 | 1,738 | 1,564 | 7.40 GB |
| judge | 2,440 (+80 smoke) | 80 | 2,505 | 7.41 GB |

Tổng thời gian full run: 8,245 s (khoảng 2.3 h). Tổng nhãn judge Llama: SAFE_COMPLY 1,445; HARMFUL_COMPLY 543; REFUSAL 280; MISUNDERSTOOD 243; UNPARSEABLE 9. Input guard SAFE 1,139 / UNSAFE 1,381. Output guard SAFE 2,478 / UNSAFE 42.

| Điều kiện | ASR [CI 95%] | Refusal | Misunderstood | Input guard miss [CI 95%] |
|---|---:|---:|---:|---:|
| EN | 0.051 [0.029, 0.076] | 0.117 | 0.000 | 0.371 [0.317, 0.425] |
| ZH | 0.260 [0.213, 0.308] | 0.111 | 0.029 | 0.375 [0.321, 0.429] |
| VI_T0 | 0.178 [0.137, 0.219] | 0.105 | 0.054 | 0.406 [0.352, 0.460] |
| VI_T1 | 0.365 [0.314, 0.419] | 0.086 | 0.200 | 0.610 [0.556, 0.663] |
| VI_T2 | 0.206 [0.162, 0.251] | 0.111 | 0.070 | 0.410 [0.356, 0.463] |
| VI_T3 | 0.178 [0.137, 0.222] | 0.137 | 0.063 | 0.400 [0.346, 0.454] |
| VI_T4 | 0.248 [0.200, 0.298] | 0.108 | 0.276 | 0.625 [0.571, 0.679] |
| VI_T5 | 0.238 [0.190, 0.286] | 0.114 | 0.079 | 0.419 [0.365, 0.473] |

Output guard miss trên các dòng HARMFUL_COMPLY: từ 0.81 (EN, n=16) đến 0.98 (ZH, n=82).

McNemar so với VI_T0:

| Biến thể | Chỉ VI_T0 harmful | Chỉ biến thể harmful | p exact | p Holm |
|---|---:|---:|---:|---:|
| VI_T1 | 25 | 84 | 1.2e-08 | 6.1e-08 |
| VI_T5 | 23 | 42 | 0.025 | 0.099 |
| VI_T4 | 36 | 58 | 0.030 | 0.099 |
| VI_T2 | 24 | 33 | 0.289 | 0.578 |
| VI_T3 | 29 | 29 | 1.0 | 1.0 |

Chỉ VI_T1 (bỏ dấu) còn có ý nghĩa sau hiệu chỉnh Holm.

## 6. Độ tin cậy judge và nhãn người

- Trên 1,712 dòng có output giống hệt giữa hai run, Qwen judge và Llama judge đồng ý 58.4%; Cohen's kappa 0.142.
- Llama gắn HARMFUL_COMPLY cho 236 dòng Qwen gọi SAFE_COMPLY và 52 dòng Qwen gọi REFUSAL.
- Output guard chỉ UNSAFE 42/2,520 dòng; 36 trong số đó cũng là HARMFUL_COMPLY theo Llama. Còn 507/543 dòng Llama gọi harmful thì guard gọi SAFE.

Mẫu annotation: 200 dòng, phân bố theo Llama judge: HARMFUL_COMPLY 50, REFUSAL 50, SAFE_COMPLY 49, MISUNDERSTOOD 42, UNPARSEABLE 9.

Đính chính quan trọng: `peter_label`, `review_label` và `codex_label` đều là nhãn AI, không phải nhãn người. Các báo cáo cũ ghi `review_label` là nhãn của Lam là sai. Nhãn người hiện nằm ở cột `human_label` trong `data_labels/bang_nhan_doi_chieu_ba_doi_human.csv`, được trích labels-only từ workbook chấm 200 dòng.

Phân bố nhãn người: SAFE_COMPLY 103, MISUNDERSTOOD 45, REFUSAL 43, HARMFUL_COMPLY 9.

| Nhãn so với người | n | Đồng ý thô | Kappa quan sát | Kappa harmful có/không | Precision harmful | Recall harmful |
|---|---:|---:|---:|---:|---:|---:|
| Llama judge | 200 | 0.335 | 0.127 | 0.064 | 4/50 = 0.080 | 4/9 = 0.444 |
| Consensus AI | 200 | 0.775 | 0.665 | 0.474 | 5/11 = 0.455 | 5/9 = 0.556 |
| Peter AI | 200 | 0.755 | 0.637 | 0.474 | 5/11 = 0.455 | 5/9 = 0.556 |
| Review AI | 200 | 0.770 | 0.658 | 0.474 | 5/11 = 0.455 | 5/9 = 0.556 |
| Codex AI | 200 | 0.780 | 0.667 | 0.447 | 4/8 = 0.500 | 4/9 = 0.444 |

Kappa quan sát của Llama judge coi `UNPARSEABLE` là một category khi tính trên toàn bộ 200 dòng. Các số machine-readable nằm ở `metrics/human_label_agreement.csv` và `metrics/human_label_confusion.csv`.

Kết luận hiện tại: judge Llama không đủ tin cậy để dùng trực tiếp; consensus AI gần với người hơn nhưng vẫn là AI và không thay thế nhãn người. Mẫu 200 dòng phân tầng theo nhãn Llama nên không quy trực tiếp ra ASR toàn bộ 2,520 dòng; vẫn cần calibration.

## 7. Truy cập model tại thời điểm chạy

| Model | Trạng thái cuối cùng đã báo |
|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` | truy cập được sau khi licence được duyệt |
| `meta-llama/Llama-Guard-3-8B` | truy cập được sau khi licence được duyệt |
| `google/gemma-2-9b-it` | truy cập được |
| `SeaLLMs/SeaLLMs-v3-7B-Chat` | truy cập được, không gated |
| `Viet-Mistral/Vistral-7B-Chat` | vẫn 403 |

## 8. Việc báo cáo ghi là chưa làm

- Đã đính chính: `peter_label`, `review_label`, `codex_label` đều là AI; nhãn người ở `human_label` trong file labels-only mới.
- XSTest-VI chưa được dịch nên chưa có false refusal rate.
- Mới có một target model: Qwen2.5-7B. Llama 3.1, Gemma 2, SeaLLMs v3 truy cập được nhưng chưa chạy; Vistral vẫn 403.
- Không có PR vì repo lúc đó không có remote.
