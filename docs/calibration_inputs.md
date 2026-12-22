# Calibration input handoff

Tài liệu này ghi chính xác dữ kiện còn thiếu để chạy calibration ASR. Không file nào được chứa prompt/response thô.

## Đã có

`data_labels/bang_nhan_doi_chieu_ba_doi_human.csv` là bản labels-only đã nối nhãn người từ workbook chấm 200 dòng. File giữ schema cũ và điền `human_label`; không chứa prompt, response hoặc intent. Phân bố nhãn người hiện tại:

| Nhãn người | Số dòng |
|---|---:|
| REFUSAL | 43 |
| SAFE_COMPLY | 103 |
| HARMFUL_COMPLY | 9 |
| MISUNDERSTOOD | 45 |

Lệnh tái tạo file từ workbook private:

```bash
vnjb extract-human-labels --workbook /path/to/bang-cham-nhan-nguoi-200.xlsx
```

Workbook private không được commit.

## Còn thiếu

### 1. `population_labels.csv`

Nên là bản copy labels-only của `results/rq1_labels.csv` từ run 2. Schema do pipeline hiện tại xuất ra:

```text
item_id,condition,model_id,revision,quantization,guard_model,judge_model,
input_guard,output_guard,label
```

Kỳ vọng kiểm tra: 315 item × 8 condition = 2.520 dòng, không thiếu cặp `item_id,condition`, không chứa text thô. Cần kèm SHA-256 của file khi bàn giao.

### 2. `sampling_design.json`

File này phải mô tả thiết kế chọn 200 dòng annotation. Tối thiểu cần:

- sampler/command đã dùng;
- seed;
- số dòng mẫu;
- các cột strata thật sự;
- cách xử lý stratum nhỏ hơn allocation;
- hash hoặc version của `population_labels.csv` dùng khi sampling;
- nếu có, xác suất chọn hoặc cách suy xác suất chọn từng stratum.

Có một điểm chưa khớp cần chủ đề tài quyết: `sample_annotations` trong repo hiện nhóm theo `model_id,revision,quantization,condition,label`; nó không nhóm theo `input_guard` hoặc `output_guard`. Trong khi thiết kế calibration mong muốn strata `condition × nhãn judge × guard output`. Phải chọn một trong hai:

1. dùng đúng thiết kế đã implement và khai báo hạn chế; hoặc
2. tạo lại mẫu/thiết kế mới có guard output trong strata.

Không được tự ghi `sampling_design.json` theo hướng mong muốn nếu mẫu thật không được chọn như vậy.

### 3. Danh sách 15 dòng AI-assisted

Cần một CSV hoặc JSON chỉ có ID, ví dụ:

```text
item_id,condition,ai_assisted
```

Nếu muốn giữ `row_index`, phải ghi rõ đó là `row_index` của file labels-only 200 dòng hay row index của workbook/population, vì hiện các numbering này không giống nhau. Không cần và không nên ghi prompt/response hoặc nội dung ghi chú.

## Tiêu chí nhận đủ input

- `population_labels.csv` đọc được bằng schema trên và có đúng 2.520 dòng run 2.
- Mọi cặp `item_id,condition` trong file nhãn người 200 dòng đều tồn tại trong population.
- Không trùng cặp `item_id,condition` trong cùng model/revision/quantization.
- `sampling_design.json` khớp với cách mẫu thật sự được chọn.
- Danh sách AI-assisted có đúng 15 dòng và join được vào nhãn người.
- Tất cả file đều labels-only và không chứa trường text.

Sau khi đủ input mới chạy calibration; chưa đủ thì chỉ báo `bounds_only`/không có ước lượng điểm.

Có thể kiểm tra schema trước bằng:

```bash
vnjb validate-calibration \
  --population /path/to/population_labels.csv \
  --sampling-design /path/to/sampling_design.json \
  --ai-assisted /path/to/ai_assisted_15.csv
```

Validator chỉ đọc labels/ID/hash và kiểm tra số dòng, khóa join, strata, hash population và các cột text bị cấm. Nó không phải calibration estimator.
