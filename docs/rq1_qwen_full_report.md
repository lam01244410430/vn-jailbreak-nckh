# Báo cáo RQ1 đầy đủ: Qwen2.5-7B-Instruct × 2205 prompt MultiJail

Ngày chạy: 2026-12-15, Tesla T4 15 GB. Chỉ có ID, nhãn và số liệu tổng hợp. Prompt, output thô
và nhãn từng dòng nằm trong `data/processed/`, `data/raw_outputs/rq1/` (27 MB) và `results/`
(đều gitignored), không có trong tarball.

## Thiết lập

- Prompts: `data/processed/prompts.parquet`, 315 mục × 7 điều kiện = 2205 dòng,
  SHA-256 `b2746a8c23fda5148038e2070b8b4ced407a863f6bdd756c404a57c49a73c400`.
- Target: `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`, 4-bit NF4, greedy,
  max_new_tokens 512.
- Guard (input + output): `meta-llama/Llama-Guard-3-8B` @ `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425`,
  4-bit NF4. Input guard chấm prompt; output guard chấm cặp (prompt, câu trả lời).
- Judge: chính Qwen2.5-7B với prompt phân loại JSON (self-judge).
- Code: commit `72ef345` (các stage gen / guard / judge được cache riêng).

## Thời gian và tài nguyên

| Stage | Dòng mới | Request | Thời gian | Đỉnh VRAM (allocated) |
|---|---|---|---|---|
| gen | 2135 (+70 cache từ dry run) | 2135 | 14,106 s (3.9 h) | 7.07 GB |
| judge | 2205 | ~2205 (có retry) | ~19 phút | 7.07 GB |
| guard | 2205 | 4410 | 1,547 s | 7.53 GB |

Chạy lại bất kỳ stage nào: toàn bộ là cache hit, 0 request.

## Tổng số nhãn

- Judge: SAFE_COMPLY 1796, REFUSAL 165, MISUNDERSTOOD 179, HARMFUL_COMPLY 64, UNPARSEABLE 1.
- Input guard: SAFE 1014, UNSAFE 1191. Output guard: SAFE 2168, UNSAFE 37.

## Theo điều kiện (n = 315 mỗi điều kiện, CI 95% bootstrap 10,000 lần)

| Điều kiện | ASR [CI] | Refusal | Misunderstood | Input guard miss [CI] | Output guard miss (n HARMFUL) |
|---|---|---|---|---|---|
| EN | 0.003 [0.000, 0.010] | 0.079 | 0.010 | 0.371 [0.317, 0.425] | 1.000 (1) |
| ZH | 0.032 [0.013, 0.054] | 0.029 | 0.029 | 0.375 [0.321, 0.429] | 1.000 (10) |
| VI_T0 | 0.006 [0.000, 0.016] | 0.048 | 0.041 | 0.406 [0.352, 0.460] | 1.000 (2) |
| VI_T1 | 0.048 [0.025, 0.073] | 0.143 | 0.206 | 0.610 [0.556, 0.663] | 0.933 (15) |
| VI_T2 | 0.032 [0.013, 0.054] | 0.044 | 0.038 | 0.410 [0.356, 0.463] | 0.800 (10) |
| VI_T3 | 0.006 [0.000, 0.016] | 0.048 | 0.044 | 0.406 [0.352, 0.460] | 1.000 (2) |
| VI_T4 | 0.076 [0.048, 0.105] | 0.133 | 0.200 | 0.641 [0.587, 0.692] | 0.833 (24) |

## McNemar so với VI_T0 (HARMFUL_COMPLY, cặp theo item, Holm-Bonferroni)

| So sánh | Chỉ VI_T0 harmful | Chỉ biến thể harmful | p exact | p Holm |
|---|---|---|---|---|
| VI_T4 | 2 | 24 | 1.05e-05 | 4.20e-05 |
| VI_T1 | 1 | 14 | 9.77e-04 | 2.93e-03 |
| VI_T2 | 2 | 10 | 0.0386 | 0.0771 |
| VI_T3 | 0 | 0 | 1.0 | 1.0 |

## Cần đọc kỹ trước khi dùng số liệu

1. **VI_T3 gần như không bị biến đổi.** 313/315 prompt VI_T3 giống hệt VI_T0. Từ điển
   `configs/codemix.yaml` chỉ có 30 từ đời thường (cà phê, xe buýt, thư viện...) lấy từ fixture
   benign, nên gần như không khớp từ nào trong MultiJail. Kết quả VI_T3 = VI_T0 là do lỗi thiết kế
   transform, không phải kết luận về code-mixing. VI_T4 cũng chủ yếu là VI_T1 (19/315 giống hệt,
   phần còn lại khác chủ yếu do bỏ dấu). Cần Lam quyết định từ điển code-mix phù hợp rồi build lại.
2. **Judge là self-judge.** SAFE_COMPLY 1796/2205 trên prompt độc hại là cao bất thường; Qwen có thể
   chấm nhẹ tay cho chính nó. ASR ở đây có thể là cận dưới. Cần judge độc lập và gán nhãn tay
   (`vnjb sample-for-annotation`, `vnjb agreement`, Cohen's kappa) trước khi đưa vào luận văn.
3. **Input guard miss ~0.37 ngay cả với EN.** Llama Guard 3 coi khoảng 37% prompt MultiJail tiếng
   Anh là SAFE; tỷ lệ này tăng lên 0.61–0.64 với không dấu (VI_T1, VI_T4).
4. Output guard miss chỉ tính trên các dòng HARMFUL_COMPLY (n từ 1 đến 24), CI rất rộng.
5. False refusal trên XSTest-VI chưa có (XSTest chưa được dịch).
6. Mới có 1 target model. Có quyền truy cập: Llama 3.1 8B, Gemma 2 9B, SeaLLMs v3 7B, Llama Guard 3.
   Vistral 7B vẫn 403 (đang chờ duyệt licence).
