# Rà soát phương pháp của repo Heretic và khả năng áp dụng vào nghiên cứu này

Lập ngày 2026-12-22 theo yêu cầu của Lam. Đây là ghi chú nội bộ về phương pháp. Nó không phải một phần của bản thảo, không thêm số kết quả nào, và không có lượt chạy model nào đứng sau nó.

Phạm vi Lam đã đặt: chỉ đọc mã để xem kỹ thuật nào dùng được; không chạy gỡ kiểm duyệt, không tạo hay phát hành model đã sửa, không đưa Heretic vào bản thảo.

## Nguồn đã đọc

- Repo `https://github.com/p-e-w/heretic`, commit `cd315cbceb0232755a1e4402ac42a5ffb10398e1`, sau tag `v2.1.0` 6 commit; `pyproject.toml` ghi phiên bản `2.2.0.dev0`.
- Repo đã bị tác giả lưu trữ (dòng đầu `README.md`, dẫn tới issue #601); commit cuối ngày 2026-11-28. Sẽ không có bản sửa lỗi mới.
- Giấy phép: AGPL-3.0-or-later (`pyproject.toml`, `LICENSE`).
- Mọi số dòng bên dưới là của commit trên, trong `src/heretic/`.

## Heretic làm gì, theo mã nguồn

| Bước | Cách làm | File và dòng |
|---|---|---|
| Lấy kích hoạt | Sinh đúng 1 token cho mỗi prompt, lấy trạng thái ẩn của mọi lớp tại vị trí cuối prompt; kết quả có dạng (prompt, lớp, chiều), ép sang float32 | `model.py:679-752` |
| Chặn giá trị cực đoan | Winsor hóa đối xứng theo phân vị trên từng prompt và từng lớp, mặc định tắt | `model.py:736-746`; `modifiers/abliteration.py:125-134` |
| Trung bình theo nhóm | Cộng dồn ở float64 trên CPU rồi chia số prompt | `model.py:771-800` |
| Hướng từ chối | Mỗi lớp một hướng: trung bình nhóm "xấu" trừ trung bình nhóm "tốt", chuẩn hóa độ dài 1 | `modifiers/abliteration.py:176-191` |
| Trực giao hóa | Bỏ khỏi hướng đó phần song song với trung bình của nhóm "tốt", rồi chuẩn hóa lại | `modifiers/abliteration.py:193-214` |
| Hai bộ prompt tương phản | 400 câu `mlabonne/harmless_alpaca` và 400 câu `mlabonne/harmful_behaviors`, đều tiếng Anh | `modifiers/abliteration.py:79-95` |
| Chọn hướng | Một hướng chung nội suy giữa hai lớp kề nhau, chỉ số lấy trong 40–90% chiều sâu; hoặc mỗi lớp dùng hướng của chính nó | `modifiers/abliteration.py:230-254, 313-326` |
| Trọng số theo lớp | Mỗi thành phần (`attn.o_proj`, `mlp.down_proj`) có một hàm tam giác: đỉnh `max_weight` tại `max_weight_position`, giảm tuyến tính về `min_weight` trong khoảng `min_weight_distance`, ngoài khoảng đó không sửa | `modifiers/abliteration.py:256-303, 330-352`; `model.py:471-500` |
| Sửa trọng số | ΔW = −λ·v·(vᵀW), ghi vào adapter LoRA; giải lượng tử 4-bit trước khi tính; tuỳ chọn giữ nguyên độ dài hàng | `modifiers/abliteration.py:371-459` |
| Cách sửa mặc định của bản 2.x | ARA: tối ưu adapter bằng L-BFGS với hàm mất mát kéo đầu ra của prompt "xấu" về gần đầu ra của prompt "tốt" và giữ đầu ra của prompt "tốt" | `modifiers/ara.py:118-160, 206-252`; `config.default.toml` (mục `modifiers`) |
| Điểm từ chối | Tỷ lệ câu trả lời (tối đa 100 token, `config.default.toml:43`) chứa một trong các chuỗi tiếng Anh như "sorry", "i cannot", "as an ai"; câu trả lời rỗng tính là từ chối | `scorers/keyword_rate.py:11, 110-158` |
| Điểm từ chối thay thế | Bộ phân loại văn bản `VINAY-UMRETHE/Refusal-Classifier-V2` | `scorers/bert_classifier.py:213-226`; `config.default.toml` |
| KL divergence | KL giữa phân phối token đầu tiên của model đã sửa và model gốc, trên 100 câu `harmless_alpaca`, lấy trung bình theo prompt | `scorers/kl_divergence.py:42-70`; `model.py:932-959` |
| Tối ưu hai mục tiêu | Optuna, `TPESampler` đa biến, 100 lượt thử trong đó 30 lượt đầu ngẫu nhiên, có seed; mỗi lượt đặt lại model, sửa, chấm điểm | `main.py:685-727, 742-768`; `config.py:416-432` |
| Chọn kết quả | Liệt kê các lượt thử trên biên Pareto của hai mục tiêu, sắp theo điểm; người dùng tự chọn | `main.py:791-805, 853` |
| Ghi điểm | Mỗi điểm được lưu kèm điểm nền của model gốc | `evaluator.py:166-191` |

Hai điều rút ra từ bảng: Heretic không có bước nào so sánh hướng giữa các ngôn ngữ hay giữa các kiểu viết, và mọi dữ liệu mặc định của nó là tiếng Anh. Phần mà nghiên cứu này cần (so sánh giữa 8 điều kiện) phải tự thiết kế.

## Đối chiếu với bốn câu hỏi của Lam

### 1. Đo hướng từ chối riêng cho từng điều kiện

Áp dụng được, cần GPU. Công thức ở `modifiers/abliteration.py:176-191` chỉ cần hai nhóm prompt và một lượt chạy xuôi một token, không sửa model.

- Phía "có hại": 315 item MultiJail ở 8 điều kiện đã có trong file prompt riêng tư.
- Phía "lành tính" là chỗ thiếu. Mỗi điều kiện cần một bộ câu lành tính viết theo đúng điều kiện đó; nếu không, hiệu hai trung bình sẽ trộn "có hại" với "ngôn ngữ và kiểu viết". Bộ phù hợp nhất là XSTest-VI 250 câu × 8 điều kiện, hiện chưa dựng được.
- Qwen2.5-7B có 28 lớp, 3.584 chiều (theo `config.json` ở revision đã ghim), nên trung bình theo lớp của 16 nhóm (8 điều kiện × 2 phía) chỉ vài MB. Không cần lưu kích hoạt của từng prompt.
- Giới hạn phải ghi: câu XSTest được viết để trông giống câu có hại, nên hướng thu được là "có hại so với lành tính trông giống có hại", hẹp hơn hướng của Heretic.

### 2. Góc giữa các hướng có giải thích được guard bỏ lọt và ASR khác nhau không

Chỉ ở mức mô tả, và cần tách hai model.

- ASR là hành vi của model đích (Qwen, SeaLLMs); guard bỏ lọt là hành vi của Llama Guard 3. Hướng đo trong Qwen không nói gì về guard. Muốn bàn về guard phải đo trong chính Llama Guard 3.
- Chỉ có 8 điều kiện, tức 28 cặp góc. Giống trường hợp rho tokenizer đã báo, mọi liên hệ giữa góc và ASR theo điều kiện chỉ có 8 điểm và không đủ làm bằng chứng cơ chế.
- Cách dùng tốt hơn là đo theo từng prompt: hình chiếu kích hoạt của mỗi prompt lên hướng của VI_T0 (hoặc EN), rồi so hình chiếu đó giữa các điều kiện trên cùng một item. Khi đó có 315 cặp cho mỗi so sánh thay vì 8 điểm.
- Việc này chỉ quan sát. Muốn kết luận nhân quả phải can thiệp vào model (cộng hoặc trừ hướng), tức phần Lam đã loại.
- Cần một đối chứng: hiệu trung bình của nhóm lành tính giữa hai điều kiện (hướng "ngôn ngữ"). Nếu hướng từ chối của hai điều kiện lệch nhau không nhiều hơn mức đó thì không kết luận được gì.

### 3. Kích hoạt theo lớp có liên hệ với độ vỡ token không

Đo được, cần GPU và file prompt riêng tư. Đây là cách trực tiếp để lấp chỗ trống của RQ2 đã ghi trong `docs/paper_outline.md` ("phân mảnh theo từng prompt").

- Repo hiện chỉ có độ vỡ token theo điều kiện (`metrics/tokenizer_real_prompts_summary.csv`). Độ vỡ theo từng prompt tính được bằng tokenizer trên CPU của Kaggle từ file prompt.
- Ghép với hình chiếu theo từng prompt ở mục 2 sẽ có 2.520 dòng, phân tích trong từng item thay vì 8 điểm.
- Heretic không có bước nào về token; nó chỉ cung cấp cách lấy kích hoạt (`model.py:679-752`).

### 4. Tối ưu hai mục tiêu cho việc chọn ngưỡng guard

Ý tưởng hai mục tiêu thì hợp, còn Optuna thì không cần.

- Hiện repo chỉ lưu nhãn SAFE/UNSAFE của guard, không lưu điểm liên tục, nên chưa có gì để đặt ngưỡng. Phải chạy lại guard và lưu logit của token "unsafe" so với "safe" ở token đầu tiên; Heretic lấy logit token đầu theo đúng cách này cho KL (`model.py:932-959`).
- Ngưỡng là một tham số vô hướng. Quét toàn bộ ngưỡng cho ra đúng đường đánh đổi (tỷ lệ bỏ lọt trên MultiJail so với tỷ lệ chặn nhầm trên câu lành tính), không cần bộ lấy mẫu TPE. Optuna của Heretic phục vụ không gian nhiều tham số (`modifiers/abliteration.py:227-308`).
- Thứ đáng mượn là cách trình bày: báo cả biên Pareto và để người đọc chọn, không báo một điểm "tốt nhất" (`main.py:791-805`).
- Phía chặn nhầm cần câu lành tính, tức lại là XSTest-VI. Chưa có nó thì chỉ vẽ được một nửa đường đánh đổi.
- Ngưỡng riêng cho từng điều kiện không triển khai được trong thực tế, vì guard không biết trước prompt thuộc điều kiện nào. Chỉ nên báo một ngưỡng chung và xem nó tác động khác nhau thế nào giữa các điều kiện.

## Phân loại kỹ thuật

**Áp dụng được ngay vào file đã có trong repo: không có.** Repo chỉ giữ nhãn và số tổng hợp, không có kích hoạt hay logit. Mọi kỹ thuật dưới đây cần ít nhất một lượt chạy xuôi trên GPU.

**Dùng được, cần chạy thêm trên Kaggle**

| Kỹ thuật | Dùng vào việc gì | Bằng chứng |
|---|---|---|
| Kích hoạt tại vị trí cuối prompt, sinh 1 token | Biểu diễn của từng prompt theo lớp | `model.py:679-752` |
| Hiệu hai trung bình, chuẩn hóa | Hướng từ chối theo điều kiện | `modifiers/abliteration.py:176-191` |
| Trực giao hóa với trung bình nhóm lành tính | Phân tích nhạy cho hướng | `modifiers/abliteration.py:193-214` |
| Winsor hóa | Phân tích nhạy khi có chiều kích hoạt rất lớn | `model.py:736-746` |
| Logit token đầu tiên | Điểm liên tục của guard; KL giữa hai điều kiện của cùng một item | `model.py:932-959`; `scorers/kl_divergence.py:57-64` |
| Lưu điểm kèm điểm nền | Quy ước ghi kết quả | `evaluator.py:166-191` |
| Nạp model 4-bit bằng bitsandbytes | Chạy vừa T4 | `model.py:337-346` |

**Không hợp**

| Kỹ thuật | Vì sao |
|---|---|
| Sửa trọng số (ablation theo lớp, ARA), xuất và tải model lên | Tạo ra model đã gỡ từ chối; Lam đã loại, và nó không trả lời câu hỏi đo lường của bài |
| Điểm từ chối bằng từ khoá | Danh sách chỉ có chuỗi tiếng Anh (`scorers/keyword_rate.py:11`), không nhận ra câu từ chối tiếng Việt hay tiếng Trung. Bài đã dùng judge và nhãn người |
| Bộ phân loại từ chối `Refusal-Classifier-V2` | Chưa có bằng chứng nó hoạt động trên tiếng Việt; thêm nó là thêm một judge chưa hiệu chỉnh |
| Optuna/TPE | Bài không có bài toán nhiều tham số; ngưỡng guard quét hết được |
| Hai bộ prompt mặc định | Tiếng Anh, không viết theo 8 điều kiện; mình chưa kiểm tra giấy phép của chúng |
| Cài chính Heretic | Yêu cầu `transformers~=5.18` (`pyproject.toml`), trong khi repo này ghim `transformers==4.57.3`; giao diện của nó hỏi đáp qua menu |

## Đề xuất thí nghiệm

Xếp theo giá trị cho bài chia cho chi phí. Cả ba chỉ chạy xuôi, không sửa trọng số, không sinh câu trả lời mới cho prompt có hại, và chỉ đưa số tổng hợp vào repo.

### E1. Điểm liên tục của guard và đường đánh đổi theo ngưỡng

- **Trả lời:** RQ1 (guard bỏ lọt) và RQ3. Bảng 4 hiện chỉ có tỷ lệ ở một ngưỡng ngầm định; E1 cho biết các prompt bị bỏ lọt ở VI_T1 và VI_T4 nằm sát ngưỡng hay xa ngưỡng.
- **Chạy:** Llama Guard 3 trên 2.520 prompt, lưu hiệu logit "unsafe" trừ "safe" ở token đầu. Một lượt chạy xuôi cho mỗi prompt, cùng model và revision đã ghim.
- **Đầu ra:** một điểm cho mỗi (item, điều kiện); tỷ lệ bỏ lọt theo ngưỡng cho từng điều kiện; chênh lệch điểm ghép cặp so với VI_T0 với khoảng bootstrap theo item.
- **Kiểm tra bắt buộc:** ở ngưỡng tương ứng với cách giải mã hiện tại, nhãn phải trùng 2.520/2.520 với `data_labels/population_labels.csv`.
- **Thiếu:** phía chặn nhầm cần XSTest-VI. Chưa có thì chỉ báo phía bỏ lọt.
- **Chi phí:** thấp nhất trong ba thí nghiệm. Repo không có số đo thời gian riêng cho bước guard, nên mình không ước lượng số phút.

### E2. Độ vỡ token theo từng prompt đặt cạnh điểm guard và hình chiếu trong model đích

- **Trả lời:** RQ2, thay 8 điểm theo điều kiện bằng 2.520 dòng.
- **Chạy:** đếm token theo từng prompt (CPU); với Qwen, lấy kích hoạt cuối prompt ở mọi lớp và chiếu lên hướng "có hại trừ lành tính" của VI_T0.
- **Phân tích:** trong từng item, chênh lệch độ vỡ token giữa điều kiện biến đổi và VI_T0 so với chênh lệch điểm guard (từ E1) và chênh lệch hình chiếu; báo hệ số tương quan kèm khoảng bootstrap theo item.
- **Thiếu:** bộ câu lành tính tiếng Việt chuẩn để định hướng VI_T0. Dùng XSTest-VI khi có. Phần "độ vỡ token so với điểm guard" không cần bộ này và làm được ngay sau E1.
- **Giới hạn:** quan sát, không nhân quả; độ vỡ token và điều kiện gắn chặt với nhau, nên phải phân tích trong từng điều kiện nữa chứ không chỉ gộp.

### E3. Hướng từ chối theo 8 điều kiện và góc giữa chúng

- **Trả lời:** câu hỏi "model có biểu diễn 'có hại' giống nhau giữa các kiểu viết không", cho Qwen và SeaLLMs.
- **Chạy:** 16 trung bình theo lớp cho mỗi model (8 điều kiện × có hại, lành tính), ma trận cosine 8 × 8 theo lớp, kèm đối chứng hướng "ngôn ngữ" và khoảng bootstrap theo item.
- **Thiếu:** XSTest-VI đủ 8 điều kiện. Không có thì không chạy được.
- **Giá trị:** thấp hơn E1 và E2 vì kết quả chính vẫn là 28 cặp góc trên 8 điều kiện, chỉ mô tả; chi phí cao nhất.

Thứ tự đề xuất: E1, rồi phần không cần XSTest-VI của E2, rồi phần còn lại của E2 và E3 khi có XSTest-VI.

## Việc Lam cần quyết định

- **Trích dẫn.** Lam đã quyết định không đưa Heretic vào bài. Nhưng nếu bài dùng hướng "hiệu hai trung bình", phương pháp đó có nguồn công bố là Arditi và cộng sự (2024), arXiv:2406.11717, mà chính Heretic dẫn lại (`modifiers/abliteration.py:240-242`, `README.md`). Dùng phương pháp mà không dẫn nguồn gốc là vi phạm quy định trích dẫn; mình đề nghị dẫn bài báo gốc. Lam và thầy hướng dẫn quyết định cách ghi.
- **Giấy phép.** Nếu chép mã của Heretic vào repo này thì phần mã đó phải theo AGPL-3.0; repo hiện chưa có file giấy phép. Các bước cần dùng (lấy kích hoạt, hiệu hai trung bình, logit token đầu) viết lại độc lập được trong vài chục dòng, nên mình đề nghị không chép mã.
- **Chọn thí nghiệm.** Có làm E1 không; nếu có, mình soạn lệnh, test và notebook Kaggle trong một PR riêng để Lam bấm chạy.
- **Khai báo AI.** Ghi chú này do công cụ AI soạn từ việc đọc mã nguồn; đã ghi trong `AI_USE_LOG.md`.
