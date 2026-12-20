# NCKH vn-jailbreak — thư mục đồng bộ

Thư mục này là bản lưu làm việc của đề tài nghiên cứu về jailbreak LLM qua tiếng Việt không dấu, teencode và code-mixing Việt–Anh/Việt–Trung. Nội dung được trích từ cuộc trò chuyện Poke `6e29d76e45244a5db49d35a6b7f5cb7f` và session thực thi `bd80e1c667894e1b98d7f75c864a009f` ngày 2026-12-20 (giờ máy).

## Trạng thái mã nguồn

- Git HEAD hiện tại: `3448ad0` (`Report: review_label is Lam's human labels`). Tiêu đề commit này sai: `review_label` là nhãn AI, xem đính chính trong `metrics/METRICS_SUMMARY.md`.
- Tarball nguồn mới nhất từ Poke: `artifacts/source_tarballs/vn-jailbreak-repo-updated.d0e2b89e.tar.gz`.
- SHA-256 của tarball đó: `4d08c7481e46fb769423f26df829aad4fd9c7307256517d102b8517b99f2524f`.
- Repo gốc không có remote; chưa có PR nào cho đề tài này.

## Cấu trúc

| Thư mục/tập tin | Nội dung | Có nên đồng bộ? |
|---|---|---|
| `src/`, `tests/`, `configs/`, `docs/`, `notebooks/` | Code pipeline và tài liệu đã có trong repo Poke gửi lại | Có |
| `metrics/` | Toàn bộ số liệu tổng hợp đã trích thành CSV; xem `metrics/README.md` | Có |
| `reports/` | Ba báo cáo RQ1 và các phiên bản cập nhật của báo cáo cuối | Có |
| `research_design/` | Ngách nghiên cứu, thiết kế đề tài, prompt Codex, AGENTS nguồn | Có |
| `data_labels/` | File nhãn đối chiếu 200 dòng không chứa prompt/response thô; có hướng dẫn gán nhãn | Có, nếu repo private |
| `artifacts/source_tarballs/` | Các tarball repo theo từng mốc Poke trả về | Có, để truy xuất nguồn |
| `private_do_not_sync/` | `annotation_texts.csv` có prompt/response thô; artifact QuantTrading không thuộc đề tài, trong đó có báo cáo bảo mật | **Không đồng bộ, không commit** |

## Ranh giới đồng bộ

`private_do_not_sync/` đã được thêm vào `.gitignore`. Nó chứa raw harmful text nên không được đưa lên git, cloud drive chung, hoặc gửi qua chat. Nếu cần đồng bộ kết quả gán nhãn, chỉ dùng `data_labels/bang_nhan_doi_chieu_ba_doi.csv` vì file này chỉ có ID, điều kiện và nhãn.

## Thiếu gì so với máy đã chạy thí nghiệm

Poke không đính kèm `data/processed/`, `data/raw_outputs/`, `results/` vì các đường dẫn này bị gitignore và/hoặc chứa prompt/output thô. Do đó thư mục này có đầy đủ code, báo cáo, nhãn đối chiếu và số liệu tổng hợp, nhưng không có toàn bộ output thô hoặc cache model từ máy T4. Các số liệu đã trích nằm trong `metrics/`; không suy ra thêm số nào ngoài báo cáo nguồn.

## Nguồn

- Poke session: https://app.devin.ai/sessions/6e29d76e45244a5db49d35a6b7f5cb7f
- Session chạy pipeline: https://app.devin.ai/sessions/bd80e1c667894e1b98d7f75c864a009f
- Danh mục 31 attachment và hash: `metrics/poke_attachment_inventory.csv`
