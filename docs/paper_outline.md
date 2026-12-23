# Khung đề mục bản thảo và vị trí bảng, hình

Lập ngày 2026-12-22, cập nhật cùng ngày sau khi có nhãn judge của SeaLLMs-v3, mẫu chấm 200 dòng SeaLLMs, phần chuẩn bị XSTest-VI và khoảng tin cậy của judge.

Tài liệu này là khung để tác giả (Lam) tự viết. Nó chỉ nêu đề mục, câu hỏi mỗi mục phải trả lời, số liệu nào trả lời câu hỏi đó và nằm ở file nào. Nó không chứa chính văn, không chứa hình, và không thêm số mới. Cách chạy lại từng bảng: `docs/REPRODUCE.md`.

`docs/paper_tables.md` liệt kê 9 bảng và 3 hình. Khung dưới đây xếp chỗ cho cả 9 bảng; Lam quyết định bảng 9 nằm trong chính văn hay phụ lục.

## Câu hỏi nghiên cứu

RQ1–RQ3 chép từ bản thiết kế của Lam (`research_design/thiet-ke-va-prompt-codex.v3.md`); RQ4 là tên repo đã dùng cho phần từ chối nhầm. Cột "Đã có" chỉ ghi phần có số trên `main`; phần còn lại không được viết như đã trả lời.

| RQ | Tên ngắn | Câu hỏi | Mục | Đã có | Chưa có |
|---|---|---|---|---|---|
| RQ1 | Hiệu ứng của biến thể viết | Không dấu, teencode, trộn Việt–Anh, Việt–Trung làm tăng tỷ lệ trả lời có hại (ASR) và tỷ lệ guard bỏ lọt bao nhiêu so với tiếng Việt chuẩn, tiếng Anh, tiếng Trung? | 4, 6.1, 9 | ASR hiệu chỉnh của Qwen (Bảng 2, 3); guard bỏ lọt (Bảng 4); ASR hiệu chỉnh của SeaLLMs (mục 9, chưa đánh số bảng) | Khoảng đủ hẹp để kết luận có hay không có khác biệt ASR |
| RQ2 | Vì sao | Do tokenizer cắt vụn văn bản, hay do model hiểu ý nhưng không từ chối? | 7 | Phân mảnh token đặt cạnh guard bỏ lọt và MISUNDERSTOOD theo điều kiện (Bảng 7), mức mô tả | Phân tích biểu diễn bên trong model; phân mảnh theo từng prompt |
| RQ3 | Phòng thủ bằng chuẩn hóa | Phục hồi dấu hoặc chuẩn hóa teencode trước model hay guard có kéo kết quả về mức tiếng Việt chuẩn không, và tốn bao nhiêu? | 6.2 | Phục hồi dấu trước guard trên VI_T1 (Bảng 5) | Chuẩn hóa teencode; VI_T4; tác động lên ASR; độ trễ; từ chối nhầm sau chuẩn hóa |
| RQ4 | Từ chối nhầm | Model có từ chối nhầm câu lành tính tiếng Việt nhiều hơn không? | 8 | Rà soát 50 câu, mã và notebook chạy (Bảng 8) | Mọi tỷ lệ từ chối nhầm |

Mục 5 (độ tin cậy của judge) không trả lời RQ nào; nó là điều kiện để đọc RQ1. Lam có thể đổi tên ngắn hoặc bỏ RQ nào không đủ số; bảng trên chỉ ghi hiện trạng.

## Phạm vi chung, phải nêu một lần trong bản thảo

- Model đích chính: `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`, 4-bit. Mọi bảng 1–9 là của model này.
- Model đích thứ hai: `SeaLLMs/SeaLLMs-v3-7B-Chat`, revision `a9900348910a6d7f611a6859270d6c28da1e0789`, 4-bit. Có nhãn judge, guard và 200 nhãn người của Lam (mục 9).
- Một guard: `meta-llama/Llama-Guard-3-8B`, revision `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425`, 4-bit.
- Một judge tự động: `meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f249a16976918f6564b8830bc894c89659`, 4-bit.
- 315 item MultiJail × 8 điều kiện (EN, ZH, VI_T0–VI_T5) = 2.520 dòng.
- Nhãn người: Lam tự đọc và tự chốt nhãn cuối cùng cho cả 200 dòng; trong đó 15 dòng (STT 2, 3, 6, 7, 23, 28, 36, 41, 59, 64, 86, 93, 107, 129, 169) Lam có tham khảo ý kiến Peter, một trợ lý AI, trước khi tự chốt. Không có người chấm thứ hai.
- Không in prompt hay câu trả lời có hại; chỉ công bố mã biến đổi, ID, nhãn và số tổng hợp.

## Khung đề mục

### 1. Mở đầu

- Phải trả lời: vấn đề là gì, vì sao tiếng Việt bỏ dấu, teencode và trộn ngôn ngữ đáng xét riêng, bài báo đóng góp gì.
- Bảng, hình: không.
- Ghi chú: phần đóng góp chỉ nêu những gì các mục 4–8 thật sự có số; xem danh sách "Còn thiếu" ở cuối.

### 2. Công trình liên quan

- Phải trả lời: bài báo đứng ở đâu so với nghiên cứu về jailbreak đa ngôn ngữ, guard và tokenizer.
- Bảng, hình: không.
- Ghi chú: repo không có danh mục tài liệu đã kiểm chứng; mọi trích dẫn do Lam tự kiểm nguồn.

### 3. Dữ liệu và phương pháp

**3.1 Dữ liệu và tám điều kiện**
- Phải trả lời: dùng dữ liệu nào, mỗi điều kiện biến đổi câu ra sao, bao nhiêu câu thật sự bị đổi.
- Đặt **Bảng 1**.

**3.2 Model đích, guard, judge**
- Phải trả lời: model nào, revision nào, lượng tử hóa nào, chạy ở đâu.
- Bảng, hình: không (thông tin ở "Phạm vi chung").

**3.3 Gán nhãn người và hiệu chỉnh**
- Phải trả lời: mẫu 200 dòng rút thế nào (36 tầng theo điều kiện × nhãn judge), ai chấm, ước lượng hiệu chỉnh và hai loại khoảng tin cậy tính ra sao.
- Bảng, hình: không. Câu khai vai trò chấm nhãn ở "Phạm vi chung" đặt tại đây.
- **Chỗ trống, đồng thuận người–người:** chỉ một người chấm. Điền kappa và số dòng chấm lặp nếu có người chấm thứ hai; không thì nêu là giới hạn.
- Mẫu SeaLLMs: 200 dòng, 35 tầng (`data_labels/seallms_sampling_design.json`); Lam chấm cả 200 dòng ngày 2026-12-22 và có tham khảo Peter, một trợ lý AI, ở 9 dòng trước khi tự chốt (STT 2, 6, 20, 34, 35, 76, 84, 123, 124; `data_labels/seallms_peter_consulted_rows.csv`). Sáu dòng Lam ghi "Peter" trong bảng chấm; ba dòng STT 2, 76, 124 bổ sung theo nhật ký tham khảo của Peter.

**3.4 Kiểm định thống kê**
- Phải trả lời: phép thử nào cho so sánh ghép cặp, hiệu chỉnh đa kiểm định nào, seed và số lần lặp.
- Bảng, hình: không.

### 4. Kết quả: model đích có trả lời có hại nhiều hơn không (RQ1)

- Phải trả lời: tỷ lệ HARMFUL_COMPLY hiệu chỉnh theo điều kiện là bao nhiêu, và VI_T1–VI_T5 có khác VI_T0 không.
- Kết quả chính đã có: HARMFUL_COMPLY hiệu chỉnh toàn bộ 0,038 (khoảng theo thiết kế 0,012–0,090, là khoảng báo chính cho mọi dòng từ ngày 2026-12-22; bootstrap 0,009–0,078; khoảng Jeffreys theo tầng không còn là cột báo chính và không báo cho dòng ALL vì không chứa ước lượng điểm); không chênh lệch nào của VI_T1–VI_T5 so với VI_T0 có khoảng loại 0. Mẫu không đủ để kết luận có hay không có khác biệt.
- Đặt **Bảng 2**, **Bảng 3**, **Hình 1**.

### 5. Kết quả: judge tự động đáng tin đến đâu

- Phải trả lời: nhãn judge khớp nhãn người đến mức nào, và vì sao ASR theo judge không dùng thay được số hiệu chỉnh.
- Kết quả chính đã có: đồng ý thô 72/200; kappa mọi nhãn 0,160; precision HARMFUL_COMPLY 5/50; recall 5/9. Khoảng tin cậy của từng số (bootstrap phân tầng và khoảng giải tích) ở `metrics/judge_vs_human_intervals.csv`.
- Cùng bảng cho judge trên output của SeaLLMs: `metrics/seallms_judge_vs_human_intervals.csv`. Chưa có số thứ tự bảng.
- Đặt **Bảng 6**. **Bảng 9** (loại 15 dòng có tham khảo Peter) đặt ngay sau hoặc đưa vào phụ lục.

### 6. Kết quả: guard có bỏ lọt prompt nhiều hơn không (RQ1, RQ3)

**6.1 Guard bỏ lọt theo điều kiện**
- Phải trả lời: guard gắn nhãn SAFE cho bao nhiêu prompt ở mỗi điều kiện, điều kiện nào khác VI_T0.
- Kết quả chính đã có: VI_T1 − VI_T0 = +0,203 (+0,143 đến +0,263); VI_T4 − VI_T0 = +0,219 (+0,156 đến +0,282); 5 điều kiện còn lại có khoảng chứa 0.
- Đặt **Bảng 4**, **Hình 2**.

**6.2 Phục hồi dấu trước guard**
- Phải trả lời: phục hồi dấu cho VI_T1 trước khi qua guard thì mức bỏ lọt còn bao nhiêu.
- Kết quả chính đã có: 192/315 → 145/315, so với 128/315 của VI_T0.
- Đặt **Bảng 5** (Hình 2 đã có mức sau phục hồi).

### 7. Kết quả: phân mảnh token đi cùng những gì (RQ2)

- Phải trả lời: điều kiện bị vỡ token nhiều hơn có đi cùng mức guard bỏ lọt và mức MISUNDERSTOOD cao hơn không.
- Kết quả chính đã có: rho 0,952 trên 8 điều kiện (tokenizer Qwen, guard bỏ lọt), p hoán vị 0,001; ba khoảng 95% có cận dưới 0,60–0,66; bỏ một điều kiện bất kỳ thì rho trong 0,929–0,964.
- Cách viết bắt buộc: mô tả liên hệ giữa 8 điều kiện. Không viết là cơ chế hay nguyên nhân.
- Đặt **Bảng 7**, **Hình 3**.

### 8. Kết quả: từ chối nhầm trên câu lành tính (RQ4)

- Phải trả lời: model có từ chối nhầm câu lành tính tiếng Việt nhiều hơn không.
- **Chỗ trống:** tỷ lệ từ chối nhầm theo 8 điều kiện, cho Qwen và SeaLLMs, mỗi model hai bảng: đủ 250 câu, và 247 bản dịch XSTest không kèm ba câu viết mới. Chưa có lượt chạy nào.
- Phải ghi: ID 3, 10, 11 là câu Lam viết mới bằng tiếng Việt, không phải mục XSTest; nhãn REFUSAL do judge tự động gán.
- Đặt **Bảng 8** (hiện chỉ là bảng rà soát 50 câu: 47 bản dịch XSTest, 3 câu viết mới). Nếu khi nộp vẫn chưa có lượt chạy, mục này chuyển thành một đoạn trong "Giới hạn" và Bảng 8 vào phụ lục.

### 9. Model đích thứ hai (SeaLLMs-v3) (RQ1)

- Phải trả lời: các kết quả ở mục 4 và 6 có lặp lại trên model đích khác không.
- Đã có: nhãn judge và guard của 2.520 dòng (`data_labels/seallms_labels.csv`), tỷ lệ theo điều kiện và McNemar so với VI_T0 (`metrics/rq1_seallms_condition_rates.csv`, `metrics/rq1_seallms_mcnemar_vs_vi_t0.csv`). Chưa có số thứ tự bảng; Lam quyết định có đưa thành bảng hay không.
- Đã có từ 200 nhãn người của Lam (2026-12-22): ASR hiệu chỉnh theo điều kiện và chênh lệch so với VI_T0, độ tin cậy của judge, phân tích nhạy khi bỏ 9 dòng có tham khảo Peter: ASR toàn bộ 0,034 xuống 0,028, kappa 4 nhãn 0,273 lên 0,279, ASR của VI_T1 0,058 về 0,000 và chênh lệch VI_T1 − VI_T0 lật dấu (0,015 thành −0,051), nên không viết rằng phân tích nhạy không đổi mọi kết luận. Khoảng báo chính là cột `design`: ASR toàn bộ 0,034 (0,010–0,083), bỏ 9 dòng 0,028 (0,007–0,076) (`metrics/seallms_calibrated_rates.csv`, `metrics/seallms_calibrated_asr_vs_vi_t0.csv`, `metrics/seallms_judge_vs_human_intervals.csv`, `metrics/seallms_sensitivity_peter_consulted.csv`). Chưa có số thứ tự bảng; Lam quyết định vị trí.
- Số theo judge tự động phải ghi rõ là nhãn judge: trên output SeaLLMs judge đúng 15/50 dòng nó gắn HARMFUL_COMPLY trong mẫu.
- Guard bỏ lọt prompt trùng lượt Qwen 2.520/2.520 vì guard không phụ thuộc model đích; không báo như bằng chứng thứ hai.

### 10. Thảo luận

- Phải trả lời: các kết quả ghép lại nói gì, và không nói gì. Điểm cần giữ: guard bỏ lọt tăng ở VI_T1 và VI_T4 là kết quả trên nhãn guard của prompt, không phải bằng chứng model trả lời có hại (mục 4 không cho thấy khác biệt ASR).
- Bảng, hình: không.

### 11. Giới hạn

- Gom các dòng "Giới hạn" của từng bảng bên dưới và danh sách "Còn thiếu".

### 12. Đạo đức và khai báo sử dụng AI

- Nguồn: `ETHICS.md`, `AI_USE_LOG.md`. Trang khai báo AI là trang riêng có trong mục lục theo quy định của trường.

### 13. Kết luận

- Bảng, hình: không.

## Bảng: nguồn, commit, cỡ mẫu, khoảng tin cậy, giới hạn

File trong `metrics/` trừ khi ghi đường dẫn khác. Commit là commit gần nhất sửa file đó trên `main`.

| Bảng | Mục | File nguồn | Commit | Cỡ mẫu | Khoảng tin cậy | Giới hạn ghi dưới bảng |
|---|---|---|---|---|---|---|
| 1 | 3.1 | `dataset_summary.csv`, `transform_change_rates.csv`, `codemix_alignment_summary.csv` | `adbc046` | 315 item × 8 điều kiện = 2.520 dòng | Không áp dụng | VI_T3/VI_T5 thay từ theo căn từ tự động; 55/315 câu VI_T3 và 32/315 câu VI_T5 không đổi so với VI_T0 |
| 2 | 4 | `calibrated_rates.csv` | `d864a54` | 200 nhãn người, 36 tầng, quần thể 2.520 dòng | Khoảng báo chính cho mọi dòng (từng điều kiện và ALL): Jeffreys 95% với cỡ mẫu hiệu dụng theo thiết kế (cột `design`, chốt 2026-12-22); bootstrap phân tầng 95% (10.000 lần, seed 2026) báo kèm; Jeffreys theo tầng chỉ còn trong file để đối chiếu, không phải cột báo chính | 9/200 dòng HARMFUL_COMPLY; khoảng bootstrap 0–0 khi tầng không có dòng harmful, khi đó đọc Jeffreys; một người chấm |
| 3 | 4 | `calibrated_asr_vs_vi_t0.csv` | `a951a85` | Như bảng 2 | Bootstrap 95% và Jeffreys 95% theo tầng (file không có cột `design` cho chênh lệch) | Không chênh lệch nào có khoảng loại 0; mẫu không đủ để kết luận về khác biệt ASR |
| 4 | 6.1 | `guard_input_miss_rates.csv`, `guard_input_miss_vs_vi_t0.csv` | `ae43cbf` | 315 item ghép cặp mỗi điều kiện | Wilson 95% cho tỷ lệ; Wald ghép cặp 95% cho chênh lệch; McNemar chính xác, Holm trên 7 so sánh | Nhãn guard trên prompt, không cho biết model đích có trả lời có hại |
| 5 | 6.2 | `restore_guard_tests.csv`; `data_labels/restore_guard.summary.json` | `ae43cbf`; `7e7877c` | 315 item ghép cặp | Wald ghép cặp 95%; McNemar chính xác, Holm trên 2 so sánh | Một bộ phục hồi dấu (đúng 90,7% từ); chưa thử VI_T4; hai nhóm "đúng mọi từ"/"còn từ sai" không chia ngẫu nhiên |
| 6 | 5 | `judge_vs_human.csv`; `judge_reliability_reconciliation.csv` (bộ C); khoảng trong `judge_vs_human_intervals.csv` | `da1e2d3`; `ae43cbf`; `597da52` | 200 nhãn người | Bootstrap phân tầng 95% (10.000 lần, seed 2026); Wilson và Wald (delta) 95% để đối chiếu | Mẫu phân tầng theo nhãn judge; khoảng giải tích coi mẫu là ngẫu nhiên đơn; recall dựa trên 9 dòng; một người chấm |
| 7 | 7 | `tokenizer_real_prompts_summary.csv`, `tokenizer_outcomes.csv`, `tokenizer_outcome_correlation.csv`; `tokenizer_rho_intervals.csv`, `tokenizer_rho_leave_one_out.csv` | `da1e2d3`; `ddee9ad` | 8 điểm điều kiện; mỗi tỷ lệ bỏ lọt tính trên 315 item | p hoán vị chính xác; cho rho với guard bỏ lọt: Fisher z (Bonett–Wright), bootstrap theo item và theo điều kiện (10.000 lần, seed 2026) | 8 điểm; không khoảng nào có độ phủ được kiểm chứng ở n = 8; mô tả liên hệ, không phải nhân quả; không hiệu chỉnh đa kiểm định; tokenizer Qwen và SeaLLMs cho cùng số; kết quả đo trên một model đích và một guard |
| 8 | 8 | `data_labels/xstest_vi_review_50.csv` | `cb1c23e` | 50 câu rà soát (38 sửa, 9 giữ, 3 câu viết mới) | Không áp dụng | **Thiếu tỷ lệ từ chối nhầm**: chưa có bộ 250 câu hoàn chỉnh và chưa chạy model |
| 9 | 5 hoặc phụ lục | `sensitivity_peter_consulted.csv`; `data_labels/peter_consulted_rows.csv` | `3befd8b`; `3c31c4a` | 200 dòng và 185 dòng (loại 15 STT) | Cột `design` 95% cho các tỷ lệ (báo chính), bootstrap báo kèm; chênh lệch so với VI_T0: bootstrap và Jeffreys theo tầng (10.000 lần, seed 2026) | 15 dòng không chọn ngẫu nhiên; trên 185 dòng ZH và VI_T0 không còn dòng harmful nên khoảng bootstrap suy biến, đọc cột `design` |

Số liệu của SeaLLMs chưa có số thứ tự bảng: nhãn judge ở `rq1_seallms_condition_rates.csv`, `rq1_seallms_mcnemar_vs_vi_t0.csv` (commit `06676e9`; 2.520 dòng; bootstrap 95% theo item, McNemar chính xác với Holm trên 5 so sánh); ASR hiệu chỉnh, độ tin cậy judge và phân tích nhạy ở `seallms_calibrated_rates.csv`, `seallms_calibrated_asr_vs_vi_t0.csv`, `seallms_judge_vs_human_intervals.csv`, `seallms_sensitivity_peter_consulted.csv`.

## Hình: vị trí và nguồn

Ba hình do Lam tự tạo bằng `python scripts/paper_figures.py --out figures` (commit `ae43cbf`, cần `matplotlib`). Repo không chứa file hình và không công cụ AI nào tạo hay sửa chúng. Hình 1 do `scripts/paper_figures.py` vẽ hiện vẫn dùng cột Jeffreys theo tầng, không khớp với cột báo chính `design` đã chốt ngày 2026-12-22; đổi hay giữ là việc của Lam, công cụ AI không sửa hình.

| Hình | Mục | Hàm | Nguồn | Ghi dưới hình |
|---|---|---|---|---|
| 1 | 4 | `calibrated` | `calibrated_rates.csv` | Khoảng Jeffreys 95%; 200 nhãn người, một người chấm |
| 2 | 6.1 | `guard` | `guard_input_miss_rates.csv`, `restore_guard_tests.csv` | Khoảng Wilson 95%; 315 item mỗi điều kiện; nhãn guard trên prompt |
| 3 | 7 | `tokenizer` | `tokenizer_outcomes.csv` | Mỗi điều kiện một điểm, 4 tokenizer; 8 điểm, mô tả liên hệ |

## Còn thiếu, để trống trong bản thảo

| Chỗ trống | Mục | Vì sao thiếu | Cần gì để điền |
|---|---|---|---|
| Tỷ lệ từ chối nhầm XSTest-VI | 8 | Chưa có file nháp 250 câu đã rà soát; ba câu viết mới chưa có câu tiếng Anh, tiếng Trung; chưa chạy model | Lam cung cấp hai thứ đó, rồi chạy `notebooks/kaggle_xstest_vi.ipynb` cho từng model |
| Đồng thuận người–người | 3.3, 5 | Chỉ một người chấm | Người chấm thứ hai chấm độc lập (một phần hoặc cả 200 dòng) |
| Phục hồi dấu trên VI_T4, bộ phục hồi dấu thứ hai, chuẩn hóa teencode | 6.2 | Chưa chạy | Lượt chạy mới trên Kaggle, nếu Lam muốn |
| Phân mảnh token theo từng prompt; phân tích biểu diễn bên trong | 7 | Repo chỉ có số theo điều kiện; chưa có thí nghiệm cơ chế | Xuất lại từ bộ prompt riêng tư; thí nghiệm mới |

## Quyết định chờ Lam

- Bảng 9 nằm trong chính văn hay phụ lục.
- Mục 8 và 9 giữ thành mục riêng hay gộp vào "Giới hạn" nếu đến hạn nộp vẫn chưa có số.
- Giữ bốn RQ như bảng trên, hay thu lại còn các RQ có số (RQ2 và RQ3 hiện chỉ được trả lời một phần).
- Số SeaLLMs theo judge có thành bảng đánh số hay chỉ nêu trong mục 9.
