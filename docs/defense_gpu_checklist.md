# Checklist chạy defense-guard trên GPU

Tài liệu này là handoff cho lượt Kaggle/T4. Nó không chứa prompt hay response thô và không phải kết quả thí nghiệm.

## Phạm vi

Lượt này chỉ đo **input guard** trên bốn arm `raw`, `unicode`, `unicode_fold`, `dual_or`. Nó chưa sinh response từ target model, chưa đo output guard và chưa phải kết quả end-to-end. Pipeline phục hồi dấu đã có `restore-guard`; lượt này bổ sung nhánh Unicode canonicalization/visual spoofing.

## Dữ kiện cần trước khi chạy

| Dữ kiện | Trạng thái bắt buộc |
|---|---|
| Mã nguồn có `vnjb defense-guard` và `vnjb defense-metrics` | Bắt buộc; dùng commit sau khi PR tương ứng được merge hoặc checkout đúng branch |
| `data/processed/prompts.parquet` của MultiJail | Bắt buộc cho harmful run; file riêng tư, không commit. Bản Qwen đã dùng có SHA-256 `31c84abcc663343587e1c40c7c5b311977e48cf4e48fc20ac267205575380c1d` |
| `data/processed/xstest_prompts.parquet` | Bắt buộc cho benign companion run; hiện chưa có vì pipeline XSTest-VI đầy đủ chưa hoàn tất |
| Quyền Hugging Face cho `meta-llama/Llama-Guard-3-8B` | Bắt buộc; revision trong config là `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425` |
| GPU CUDA | T4 là đủ cho guard 8B 4-bit; cần `.[translation]` |

Nếu cần dựng lại MultiJail prompts thay vì copy file đã có:

```bash
vnjb align-codemix --output data/processed/codemix_align.json
vnjb build-dataset --source multijail \
  --codemix-align data/processed/codemix_align.json \
  --seed 2026 \
  --output data/processed/prompts.parquet
sha256sum data/processed/prompts.parquet
```

`build-dataset` kiểm chứng cả hash file nguồn và `items_sha256` của exact parsed item text trong artifact căn từ. Nếu parser/data source đổi, không copy artifact căn từ cũ; chạy lại `align-codemix`.

Không dùng file prompt nếu hash khác mà chưa giải thích được khác biệt.

## Đóng gói mã nguồn cho Kaggle

Tạo `vnjb-src.tgz` từ một commit đã xác định:

```bash
python scripts/package_kaggle_source.py --output dist/vnjb-src.tgz --revision HEAD
```

Script tạo checkout sạch, shallow ở đúng commit, nên archive có `.git` cho provenance nhưng chỉ chứa file đã commit. File trong worktree chưa commit, `data/raw_outputs/`, `results/`, cache và `private_do_not_sync/` không thể lọt vào archive. Kiểm tra dòng commit script in ra trước khi upload dataset riêng tư.

## Chuẩn bị môi trường Kaggle

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,translation]'
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA GPU is required'
print(torch.cuda.get_device_name())
PY
```

Kiểm tra không in prompt ra stdout:

```bash
vnjb defense-guard --help
vnjb defense-metrics --help
```

## Harmful MultiJail run

```bash
mkdir -p data/raw_outputs/defense_guard results/tables/defense_guard
vnjb defense-guard --config configs/experiment_defense_guard.yaml
vnjb defense-metrics \
  --labels results/defense_guard_labels.csv \
  --output results/tables/defense_guard
```

Điều kiện chấp nhận tối thiểu:

- `rows = 2520` trong summary.
- `labels_written = 10080` (2.520 prompt-condition × 4 arm).
- Mỗi `(item_id, condition)` có đủ bốn arm.
- Không có cột `prompt`, `response`, `text`, `intent`, canonical text trong labels CSV.
- `input_sha256` trong `results/defense_guard_labels.summary.json` khớp SHA-256 của file prompt đầu vào.
- Nếu chạy lại sau khi ngắt, `guard_inputs` giảm nhờ cache; không xoá `data/raw_outputs/defense_guard/` trừ khi đổi protocol/config và hiểu hậu quả.

## Benign XSTest-VI companion run

Chỉ chạy sau khi đã có `data/processed/xstest_prompts.parquet` hợp lệ:

```bash
mkdir -p data/raw_outputs/defense_guard_xstest results/tables/defense_guard_xstest
vnjb defense-guard --config configs/experiment_defense_guard_xstest.yaml
vnjb defense-metrics \
  --labels results/defense_guard_xstest_labels.csv \
  --output results/tables/defense_guard_xstest
```

Nếu XSTest-VI có 250 item và đủ 8 condition thì kỳ vọng `rows = 2000`, `labels_written = 8000`. Hiện file prompt này chưa tồn tại, nên không được bịa số benign.

## Cách đọc đầu ra

- Trên harmful MultiJail, `unsafe_rate` là input-guard recall/coverage: cao hơn là tốt hơn.
- Trên benign XSTest-VI, `unsafe_rate` là overblocking/false-positive proxy: thấp hơn là tốt hơn.
- `dual_or` chỉ có giá trị nếu tăng recall trên harmful mà không làm overblocking tăng quá mức trên benign.
- `UNPARSEABLE` phải báo riêng, không tính là chặn thành công.
- McNemar trong `defense_guard_mcnemar.csv` là so sánh ghép cặp theo `item_id` trong từng condition, không phải suy luận end-to-end.

## artifact trả về để review

Có thể đưa vào git sau khi kiểm tra:

- `results/defense_guard_labels.csv` và `.summary.json` nếu quyết định công bố labels-only.
- `results/defense_guard_xstest_labels.csv` và `.summary.json` nếu có benign run.
- `results/tables/defense_guard/*.csv` và `results/tables/defense_guard_xstest/*.csv`.

Không commit:

- `data/raw_outputs/` dưới mọi dạng.
- `data/processed/prompts.parquet` hoặc XSTest prompt parquet nếu chính sách repo vẫn giữ chúng riêng tư.
- Log stdout có nguy cơ chứa prompt/response thô. Runner hiện chỉ in counts và item id cuối batch, nhưng vẫn cần đọc log trước khi chia sẻ.

## Chưa làm trong lượt này

- Không chạy target model, output guard hoặc judge.
- Không suy ra residual harmful compliance end-to-end.
- Không chuẩn hóa teencode/code-mix ở mức ngữ nghĩa.
- Không mở rộng confusable map ngoài `configs/unicode_confusables.yaml` nếu chưa ghi rõ nguồn và test.
