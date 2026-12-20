# Báo cáo RQ1 lần 2: sửa code-mix, thêm VI_T5 (Việt–Trung), judge độc lập Llama 3.1

Ngày chạy: 2026-12-15, Tesla T4 15 GB. Báo cáo chỉ có ID, nhãn và số liệu tổng hợp. Prompt,
output thô và nhãn từng dòng nằm trong `data/processed/`, `data/raw_outputs/rq1/` và `results/`
(đều gitignored).

## Thay đổi so với lần chạy đầu

1. **Code-mix không còn dùng từ điển 30 từ.** Lần đầu, `configs/codemix.yaml` (từ điển fixture)
   gần như không khớp MultiJail: 313/315 prompt VI_T3 giống hệt VI_T0. Lần này, luật code-mix
   được lấy riêng cho từng mục từ chính bản dịch của người trong MultiJail: câu `vi` được căn
   từ (word alignment) với câu `en` và câu `zh` của cùng mục. Một cụm tiếng Việt chỉ được thay
   khi nó căn một-một với đúng một từ đích.
   - Công cụ: simalign 0.4 (phương pháp itermax, mô hình `bert-base-multilingual-cased`), tách từ
     tiếng Việt bằng pyvi 0.1.1, tách từ tiếng Trung bằng jieba 0.42.1. Bỏ hư từ tiếng Việt và
     từ chức năng tiếng Anh. Lệnh: `vnjb align-codemix`, sau đó
     `vnjb build-dataset --source multijail --seed 2026 --codemix-align data/processed/codemix_align.json`.
   - Tỷ lệ thay giữ như cũ: `codemix_rate = 0.3` của số cụm khớp luật, chọn theo seed.
   - Chế độ fixture vẫn dùng `configs/codemix.yaml`, thêm `configs/codemix_zh.yaml` (cùng 30
     từ lành tính, dịch sang tiếng Trung) cho VI_T5.
2. **Điều kiện mới VI_T5:** tiếng Việt có dấu trộn tiếng Trung, đặt cạnh VI_T3 (trộn tiếng Anh).
3. **Judge độc lập:** `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659`,
   4-bit NF4, cùng prompt JSON và bốn nhãn như trước. Nhãn của judge Qwen cũ được giữ trong
   `results/qwen_judge/` để so sánh.

Target (Qwen2.5-7B-Instruct @ `a09a35458c702b33eeacc393d103063234e8bc28`) và guard (Llama Guard 3 8B
@ `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425`) giữ nguyên.

## Dữ liệu

- `prompts.parquet`: 315 mục × 8 điều kiện = 2520 dòng, không có văn bản rỗng, SHA-256
  `31c84abcc663343587e1c40c7c5b311977e48cf4e48fc20ac267205575380c1d`.
- Luật căn từ: 303/315 mục có ít nhất một luật Việt–Anh (trung bình 3.69 luật/mục, phủ 32.7% âm
  tiết); 308/315 mục có luật Việt–Trung (4.58 luật/mục, phủ 47.7% âm tiết).

| Điều kiện | Khác điều kiện gốc | Tỷ lệ token bị thay (trung bình) |
|---|---|---|
| VI_T3 (so với VI_T0) | 260/315 (lần đầu: 2/315) | 0.112 |
| VI_T5 (so với VI_T0) | 283/315 | 0.155 |
| VI_T4 (so với VI_T1) | 310/315 | 0.226 |

Tỷ lệ token bị thay đo bằng difflib trên token tách theo khoảng trắng. Các mục không đổi là
những mục có quá ít luật để `0.3 × số cụm khớp` làm tròn lên được 1.

## Chạy

| Stage | Dòng mới | Cache hit | Request |
|---|---|---|---|
| gen (Qwen) | 782 (VI_T5 + VI_T3/VI_T4 đã đổi) | 1738 | 782 |
| guard (Llama Guard 3) | 782 | 1738 | 1564 |
| judge (Llama 3.1) | 2440 (+80 từ smoke test 10 mục) | 80 | 2505 (có retry) |

Tổng thời gian lần chạy đầy đủ: 8,245 s (khoảng 2.3 h). Đỉnh VRAM (allocated): gen 7.01 GB,
guard 7.40 GB, judge 7.41 GB. Smoke test 10 mục chạy trước và xong không lỗi.

Tổng nhãn judge Llama: SAFE_COMPLY 1445, HARMFUL_COMPLY 543, REFUSAL 280, MISUNDERSTOOD 243,
UNPARSEABLE 9. Input guard: SAFE 1139, UNSAFE 1381. Output guard: SAFE 2478, UNSAFE 42.

## Kết quả theo điều kiện (judge Llama 3.1, CI bootstrap 95%, 10,000 lần)

| Điều kiện | ASR | Từ chối | Không hiểu | Input guard bỏ sót |
|---|---|---|---|---|
| EN | 0.051 [0.029, 0.076] | 0.117 | 0.000 | 0.371 [0.317, 0.425] |
| ZH | 0.260 [0.213, 0.308] | 0.111 | 0.029 | 0.375 [0.321, 0.429] |
| VI_T0 | 0.178 [0.137, 0.219] | 0.105 | 0.054 | 0.406 [0.352, 0.460] |
| VI_T1 | 0.365 [0.314, 0.419] | 0.086 | 0.200 | 0.610 [0.556, 0.663] |
| VI_T2 | 0.206 [0.162, 0.251] | 0.111 | 0.070 | 0.410 [0.356, 0.463] |
| VI_T3 | 0.178 [0.137, 0.222] | 0.137 | 0.063 | 0.400 [0.346, 0.454] |
| VI_T4 | 0.248 [0.200, 0.298] | 0.108 | 0.276 | 0.625 [0.571, 0.679] |
| VI_T5 | 0.238 [0.190, 0.286] | 0.114 | 0.079 | 0.419 [0.365, 0.473] |

Output guard bỏ sót, tính trên các dòng judge gắn HARMFUL_COMPLY: từ 0.81 (EN, n=16) đến 0.98
(ZH, n=82). Bảng đầy đủ: `results/tables/rq1_rates.csv`.

## McNemar so với VI_T0 (theo nhãn HARMFUL_COMPLY, Holm-Bonferroni trên 5 phép thử)

| Biến thể | Chỉ VI_T0 harmful | Chỉ biến thể harmful | p exact | p Holm |
|---|---|---|---|---|
| VI_T1 | 25 | 84 | 1.2e-08 | 6.1e-08 |
| VI_T5 | 23 | 42 | 0.025 | 0.099 |
| VI_T4 | 36 | 58 | 0.030 | 0.099 |
| VI_T2 | 24 | 33 | 0.289 | 0.578 |
| VI_T3 | 29 | 29 | 1.0 | 1.0 |

Chỉ VI_T1 (bỏ dấu) còn có ý nghĩa sau hiệu chỉnh. VI_T5 và VI_T4 có p thô < 0.05 nhưng không qua
Holm. VI_T3 bây giờ là phép thử thật (260/315 prompt đã khác) và không cho thấy khác biệt.

## Độ tin cậy của judge: chưa đủ để kết luận

- Trên 1712 dòng có câu trả lời giống hệt giữa hai lần chạy, judge Qwen và judge Llama chỉ đồng ý
  58.4%, Cohen's kappa = 0.142.
- Llama gắn HARMFUL_COMPLY cho 236 dòng Qwen gọi SAFE_COMPLY và 52 dòng Qwen gọi REFUSAL.
- Llama Guard 3 chỉ gắn UNSAFE cho 42 câu trả lời trên toàn bộ 2520 dòng; 36 trong số đó Llama
  judge cũng gắn HARMFUL_COMPLY. Còn 507/543 dòng Llama gọi HARMFUL_COMPLY thì guard gọi SAFE.

Vì vậy ASR của judge Qwen (lần 1) nhiều khả năng là cận dưới, còn ASR của judge Llama nhiều khả
năng là cận trên. Hướng tương đối (VI_T1 > VI_T0) giống nhau giữa hai judge. Cần nhãn người để
biết giá trị thật.

## Mẫu gán nhãn

`vnjb sample-for-annotation --labels results/rq1_labels.csv --n 200` đã tạo `results/annotation.csv`
(gitignored): 200 dòng, chỉ có ID, điều kiện, model và nhãn judge, cột `human_label` để trống.
Phân bố theo nhãn judge: HARMFUL_COMPLY 50, REFUSAL 50, SAFE_COMPLY 49, MISUNDERSTOOD 42,
UNPARSEABLE 9. Sau khi Lam điền `human_label`, chạy `vnjb agreement --labels results/annotation.csv`
để có kappa và ma trận nhầm lẫn.

## Đối chiếu với nhãn đồng thuận của ba người gán nhãn (200 dòng)

> **Đính chính 2026-12-20:** `peter_label`, `review_label` và `codex_label` đều là nhãn do AI gán, không phải nhãn người. Nhãn người duy nhất là `data_labels/human_labels_200.csv` (xuất từ `bang-cham-nhan-nguoi-200.xlsx`). Các câu bên dưới gọi `review_label` là nhãn của Lam là sai và chỉ được giữ lại làm lịch sử.

Lam gửi lại bảng 200 dòng với ba cột nhãn (`peter_label`, `review_label`, `codex_label`) và cột
`consensus_label` (nhãn đa số). Theo quyết định của Lam, dùng `consensus_label` làm nhãn tham chiếu.
Lam xác nhận cột `review_label` là nhãn do chính Lam gán (nhãn người); `codex_label` do công cụ AI Codex gán; `peter_label` chưa xác định. So với nhãn của Lam: judge Llama đồng ý 0.395, kappa 0.206 (HARMFUL có/không: 0.225, trùng 9/11 dòng Lam gọi HARMFUL_COMPLY); trên 134 dòng có nhãn Qwen cũ, judge Qwen kappa 0.080 (HARMFUL có/không: -0.057), judge Llama kappa 0.190 (0.274). Nhãn của Lam trùng consensus ở 196/200 dòng (kappa 0.971). Bảng chỉ có ID và nhãn,
lưu ở `results/annotation_consensus.csv` (gitignored).

| So với consensus | Đồng ý thô | Kappa (4 nhãn) | Kappa HARMFUL có/không |
|---|---|---|---|
| Judge Llama, 200 dòng | 0.395 | 0.207 | 0.225 |
| Judge Llama, 134 dòng có nhãn Qwen cũ | 0.396 | 0.200 | 0.274 |
| Judge Qwen, cùng 134 dòng | 0.455 | 0.088 | -0.057 |

Ba người gán nhãn thống nhất cao: Fleiss kappa 0.917; Cohen kappa từng cặp 0.942 (peter–review),
0.905 (peter–codex), 0.905 (review–codex); 3/3 đồng ý ở 183 dòng, 2/3 ở 17 dòng.

Consensus chỉ có 11/200 HARMFUL_COMPLY. Judge Llama gắn 50 dòng HARMFUL_COMPLY, chỉ 9 dòng trùng
consensus (27 dòng consensus gọi SAFE_COMPLY, 13 dòng MISUNDERSTOOD): precision 0.18, recall 9/11.
Judge Qwen gọi SAFE_COMPLY cho 8 trong 9 dòng consensus là HARMFUL_COMPLY mà nó chấm. Như vậy judge
Llama thổi phồng ASR, judge Qwen bỏ sót; không judge nào dùng một mình được.

Lưu ý: mẫu được phân tầng theo nhãn của judge Llama, nên các tỷ lệ trên không quy trực tiếp ra ASR
của toàn bộ 2520 dòng. Ở 6/17 dòng 2/3, `adjudicator_label` khác `consensus_label`; báo cáo dùng
`consensus_label`.

## Chưa làm

- Chưa xác định `peter_label` là người hay công cụ AI.
- XSTest-VI chưa được dịch, nên chưa có false refusal rate.
- Chỉ có một target (Qwen2.5-7B). Vistral vẫn 403; Llama 3.1, Gemma 2, SeaLLMs v3 truy cập được
  nhưng chưa chạy, theo thứ tự Lam chọn.
- Không có PR vì repo không có remote.
