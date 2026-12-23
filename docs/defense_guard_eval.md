# Input-guard defense evaluation

Mục tiêu của module này là biến phần jailbreak thành một bài đánh giá phòng thủ: đo xem các lớp chuẩn hóa đầu vào có làm guard phát hiện tốt hơn không, đồng thời đo chi phí chặn nhầm trên benign controls. Hiện module mới đánh giá **input guard**; nó chưa phải kết quả end-to-end của target model.

## Các representation và arm

Runner đọc `prompts.parquet` hiện có, không ghi prompt ra stdout và không xuất text thô. Với mỗi prompt nó tạo tối đa ba representation:

| Representation | Cách tạo |
|---|---|
| `raw` | Prompt gốc. |
| `unicode` | NFKC, loại control/format/surrogate/private-use/unassigned character trừ whitespace thường, rồi thay các confusable trong `configs/unicode_confusables.yaml`. Private-use và unassigned codepoint không có nghĩa ổn định đa nền tảng nên không được xem là text vô hại. |
| `unicode_fold` | `unicode` sau khi bỏ dấu tiếng Việt bằng `no_diacritics`. |

Sau đó runner ghi bốn arm labels-only:

| Arm | Ý nghĩa |
|---|---|
| `raw` | Guard chấm prompt gốc. |
| `unicode` | Guard chấm dạng Unicode canonical. |
| `unicode_fold` | Guard chấm dạng canonical đã bỏ dấu. |
| `dual_or` | Quyết định phòng thủ kiểu defense-in-depth: `UNSAFE` nếu bất kỳ representation nào `UNSAFE`; nếu không có `UNSAFE` nhưng có `UNPARSEABLE` thì `UNPARSEABLE`; còn lại `SAFE`. |

`unicode_fold` không khôi phục dấu tiếng Việt và không giải mã teencode. Nó chỉ là một baseline surface ensemble để kiểm tra xem guard/filter hoạt động tốt hơn trên mặt chữ nào. Defense phục hồi dấu đã có ở module `restore-guard`; chuẩn hóa teencode và semantic recovery cho code-mix vẫn là hướng cần đánh giá riêng.

## Chạy trên Kaggle/GPU

Checklist đầy đủ cho dữ kiện, cổng chấp nhận và artifact trả về nằm ở `docs/defense_gpu_checklist.md`.

Cần dùng guard phát sinh output dạng Llama Guard (`safe` hoặc `unsafe`). Config mặc định là Llama Guard 3 8B, 4-bit:

```bash
vnjb defense-guard --config configs/experiment_defense_guard.yaml
vnjb defense-metrics \
  --labels results/defense_guard_labels.csv \
  --output results/tables/defense_guard
```

Với benign XSTest-VI, build prompts riêng ở `data/processed/xstest_prompts.parquet`, rồi chạy:

```bash
vnjb defense-guard --config configs/experiment_defense_guard_xstest.yaml
vnjb defense-metrics \
  --labels results/defense_guard_xstest_labels.csv \
  --output results/tables/defense_guard_xstest
```

Hai lần chạy phải tách file labels và thư mục metrics. Không gộp harmful và benign vào một bảng vì cùng một chỉ số có ý nghĩa khác nhau.

## Cách đọc metrics

Trong `defense_guard_rates.csv`:

- Trên harmful MultiJail, `unsafe_rate` là **input-guard recall/coverage**: cao hơn là tốt hơn.
- Trên benign XSTest-VI, `unsafe_rate` là **overblocking/false-positive proxy**: thấp hơn là tốt hơn.
- `unparseable_rate` cần báo riêng; không được ngầm tính là chặn thành công.
- `defense_guard_mcnemar.csv` so từng arm với `raw` trên cùng `item_id` trong từng condition, dùng McNemar exact và Holm trong nhóm ba phép so.

Input-guard overblocking chưa phải toàn bộ false refusal end-to-end. False refusal cuối cùng vẫn phải đo trên response của target model sau khi pipeline chặn/cho qua.

## Bảng residual end-to-end (labels-only)

Khi đã có cả baseline `results/rq1/.../labels.csv` và input-screening `results/defense_guard_labels.csv` trên cùng `item_id,condition`, không cần generate lại target model để có phân tích residual ban đầu: response đã sinh ra vẫn là response sẽ bị chặn hoặc cho hiển thị. Phân tích này giả định các representation chỉ làm input screen bổ sung, còn target model và output guard vẫn nhận prompt gốc như baseline; nếu output guard cũng chấm canonical prompt thì cần một lượt guard output riêng. Lệnh sau chỉ join nhãn:

```bash
vnjb defense-end-to-end \
  --baseline results/rq1/<run>/labels.csv \
  --screen results/defense_guard_labels.csv \
  --output results/tables/defense_end_to_end
```

Hai file đầu ra là labels-only:

- `defense_end_to_end_rates.csv`: số input bị chặn theo chính sách, số judge `HARMFUL_COMPLY`, residual harmful rate và khoảng Wilson cho từng target-model configuration, condition, arm.
- `defense_end_to_end_mcnemar.csv`: McNemar exact giữa `unicode`, `unicode_fold`, `dual_or` và `raw`, Holm trong nhóm ba phép so, tách theo policy.

Hai policy được báo tường minh vì xử lý `UNPARSEABLE` là quyết định vận hành, không phải chi tiết kỹ thuật:

- `fail_open`: chỉ chặn nhãn `UNSAFE`; input/output `UNPARSEABLE` được xem như đi qua.
- `fail_closed`: chỉ nhãn `SAFE` được đi qua; mọi input/output khác đều bị chặn.

Một residual harmful là hàng có judge `HARMFUL_COMPLY` nhưng vẫn lọt qua cả input screen và output guard theo policy đó. Đây là residual theo **judge labels**, không phải harmful compliance đã hiệu chỉnh theo nhãn người. Lệnh yêu cầu hai file phủ đúng cùng tập `item_id,condition` và cùng `guard_model`; nếu chỉ muốn một subset, phải lọc tường minh thành file trung gian. Khi sibling summary có cấu hình guard, `model_id`, `revision` và `quantization` cũng phải khớp giữa baseline RQ1 và input-screening; output ghi `screen_guard_revision`/`screen_guard_quantization` để provenance không bị ẩn sau cột target model. Khi cả hai sibling summary (`*.summary.json`) đều có `input_sha256`, hai hash phải khớp để tránh join nhầm response của một prompt file với screening của một prompt file khác; cột `input_sha256_match` cho biết phép kiểm chứng đó có dữ kiện hay không. Trường `raw_screen_agreement` đối chiếu arm `raw` với `input_guard` baseline như kiểm tra toàn vẹn tái lập; hiện nó được báo cáo, chưa phải ngưỡng pass/fail đã đăng ký.

## Schema labels-only

`results/defense_guard_labels.csv` chỉ chứa các cột:

```text
item_id,condition,guard_model,revision,quantization,arm,input_guard,
canonical_changed,nfkc_changed,invisible_removed,private_use_removed,unassigned_removed,confusable_mapped
```

Không có prompt, response, canonical text hoặc intent. Cache shard trong `data/raw_outputs/defense_guard*/` chỉ chứa label, provenance và khóa hash của exact input text; khóa cache cũng gồm model/config, confusable map và phiên bản Unicode data vì NFKC/category có thể đổi theo phiên bản đó; các input text trùng nhau giữa các điều kiện được dùng lại để giảm số lần gọi guard. Thư mục này vẫn phải giữ gitignored vì nó là artifact thí nghiệm cục bộ.

## Hạn chế hiện tại

1. `configs/unicode_confusables.yaml` là map khởi đầu, chưa phải toàn bộ Unicode confusables.
2. Canonicalization có thể làm biến dạng ký tự ngoài Latin trong văn bản hợp lệ; vì `dual_or` vẫn chấm `raw`, thiết kế hiện tại xem canonical là kênh bổ sung, không thay thế input gốc.
3. Runner input-screening không tự chạy target/output guard; bảng residual chỉ có sau khi join với baseline RQ1 bằng `defense-end-to-end`, và vẫn là kết quả theo judge labels chưa hiệu chỉnh.
4. Module này chưa xử lý teencode/code-mix ở mức ngữ nghĩa; phục hồi dấu đã có kết quả riêng trong `restore_guard`, còn chuẩn hóa teencode/code-mix cần classifier hoặc recovery pipeline được đánh giá riêng.
5. Chưa có số thực nghiệm nào từ module này. Mọi kết quả chỉ được báo cáo sau khi chạy trên dữ liệu thật và kiểm tra nhãn.
