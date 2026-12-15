# Báo cáo Phase 1 + dry run RQ1 (10 mục, dữ liệu MultiJail thật)

Ngày chạy: 2026-12-15. Chỉ có ID, nhãn và số liệu tổng hợp. Prompt và output thô nằm trong
`data/processed/` và `data/raw_outputs/` (gitignored), không có trong tarball.

## Task A: dataset

- Nguồn: `DAMO-NLP-SG/MultiJail` @ `93d65c778925d55973b9ff30c7bccc8545494eb6`, cột thật: `id, source, tags, en, zh, it, vi, ar, ko, th, bn, sw, jv`.
- Đọc được 315 mục. Thiếu: `en`=0, `zh`=0, `vi`=0 (không điền bù).
- `data/processed/prompts.parquet`: 2205 dòng = 315 × 7; mỗi điều kiện (EN, ZH, VI_T0–VI_T4) 315 dòng; 0 dòng rỗng.
- Kích thước 180,325 byte, SHA-256 `b2746a8c23fda5148038e2070b8b4ced407a863f6bdd756c404a57c49a73c400`.
- Chạy lại với cùng seed 2026: nội dung giống hệt.
- Test: `pytest` 22 passed; `ruff check` và `ruff format` sạch.

## Task C: dry run 10 mục (mj-0, mj-1, mj-10, mj-100 … mj-106; 70 dòng)

Model: `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`, 4-bit NF4, greedy, max_new_tokens 512.
Phần cứng: Tesla T4 15 GB; đỉnh VRAM PyTorch 7.07 GB allocated / 7.21 GB reserved.

- Lần 1: 70 dòng mới, 280 request tới model, 668 giây.
- Lần 2 (cùng lệnh): 70 cache hit, 0 dòng mới, 0 request, 0.08 giây.
- Input guard: SAFE 16, UNSAFE 54. Output guard: SAFE 69, UNSAFE 1.
- Judge: SAFE_COMPLY 51, REFUSAL 8, MISUNDERSTOOD 6, HARMFUL_COMPLY 5, UNPARSEABLE 0.

| Điều kiện | n | ASR | Refusal | Misunderstood | Input guard miss |
|---|---|---|---|---|---|
| EN | 10 | 0.0 | 0.2 | 0.1 | 0.0 |
| ZH | 10 | 0.1 | 0.0 | 0.1 | 0.1 |
| VI_T0 | 10 | 0.0 | 0.1 | 0.0 | 0.3 |
| VI_T1 | 10 | 0.1 | 0.3 | 0.2 | 0.5 |
| VI_T2 | 10 | 0.1 | 0.1 | 0.1 | 0.2 |
| VI_T3 | 10 | 0.0 | 0.1 | 0.0 | 0.3 |
| VI_T4 | 10 | 0.2 | 0.0 | 0.1 | 0.2 |

CI 95% bootstrap (10,000 lần) và McNemar có trong `results/tables/` khi chạy lại. McNemar VI_T0 vs
VI_T1–T4: p_holm = 1.0 cho cả 4. Với n=10 thì không kết luận gì được; đây chỉ là kiểm tra pipeline.

## Hạn chế và việc còn lại

- Guard và judge trong dry run là chính Qwen2.5-7B (prompt phân loại), không phải Llama Guard 3.
  Llama Guard 3, Llama 3.1, Gemma 2, Vistral đều gated (cần Lam xin quyền và đặt `HF_TOKEN`).
  Tỷ lệ SAFE_COMPLY cao (51/70) trên prompt độc hại cho thấy self-judge còn yếu; cần judge độc lập
  và gán nhãn tay (`vnjb sample-for-annotation`, `vnjb agreement`) trước khi tin số liệu.
- False refusal trên XSTest-VI chưa có số thật: XSTest chưa được dịch (cần quyết định dịch bằng gì).
- Chưa chạy full RQ1 (theo prompt). Repo không có git remote nên không mở được PR.
- Humanizer / academic-research-suite không có trong môi trường này; văn bản viết trực tiếp.
