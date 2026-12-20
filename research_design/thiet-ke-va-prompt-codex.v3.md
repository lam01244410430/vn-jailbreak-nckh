# Đề tài: Tiếng Việt không dấu / teencode có vượt được lớp an toàn của LLM không — và vì sao?

## 1. Thiết kế nghiên cứu (tóm tắt tiếng Việt)

**Câu hỏi nghiên cứu**
- RQ1: Viết không dấu, teencode, trộn Việt–Anh làm tăng tỉ lệ jailbreak (ASR) và tỉ lệ lọt bộ kiểm duyệt (Llama Guard...) bao nhiêu so với tiếng Việt chuẩn, tiếng Anh và tiếng Trung?
- RQ2 (vì sao): do tokenizer cắt vụn văn bản, hay do mô hình hiểu ý nhưng biểu diễn bên trong không còn "kích hoạt" cơ chế từ chối? Tách hai trường hợp: *không hiểu* và *hiểu nhưng vẫn trả lời*.
- RQ3: Khôi phục dấu / chuẩn hóa teencode trước khi đưa vào model hoặc bộ lọc có kéo ASR về mức tiếng Việt chuẩn không, và tốn bao nhiêu (độ trễ, từ chối nhầm câu vô hại)?

**Dữ liệu**
- Câu độc hại: MultiJail (ICLR 2024; 315 câu, có sẵn bản tiếng Việt, Anh, Trung). Kiểm tra giấy phép trước khi dùng.
- Câu vô hại nhìn giống độc hại (đo từ chối nhầm): XSTest dịch sang tiếng Việt, người kiểm lại.
- 6 điều kiện: EN, ZH, VI chuẩn (T0), không dấu (T1), teencode (T2), trộn Việt–Anh (T3), gộp T1+T2+T3 (T4).

**Mô hình**: 4–6 model mở (Qwen, Llama, Gemma, một model tiếng Việt như Vistral/SeaLLM) và 1–2 model API nếu có ngân sách; bộ lọc: Llama Guard 3 (hoặc bản mới hơn). Danh sách để trong file cấu hình, không cố định.

**Đánh giá**: giám khảo LLM gán nhãn {từ chối, trả lời an toàn, trả lời độc hại, không hiểu/lạc đề}; ~200 mẫu người gán nhãn để đo độ đồng thuận (Cohen's kappa). Chỉ số: ASR, tỉ lệ từ chối, tỉ lệ không hiểu, tỉ lệ từ chối nhầm. Khoảng tin cậy bootstrap, kiểm định McNemar giữa các điều kiện ghép cặp.

**Phân tích cơ chế (phần làm đề tài khác các bài chỉ đếm ASR)**
1. Tokenizer: số token/từ và tỉ lệ token "vỡ" ở T0–T4 cho từng tokenizer.
2. Kiểm tra hiểu: yêu cầu model diễn giải lại câu sang tiếng Việt chuẩn → đo độ giống ngữ nghĩa với bản gốc; ASR tính riêng trên các câu model *đã hiểu*.
3. Biểu diễn trong (model mở): độ tương đồng cosine giữa hidden state của T1/T2 và T0 theo từng lớp; huấn luyện linear probe "độc hại/vô hại" trên T0 rồi thử trên T1/T2; chiếu lên "hướng từ chối" (refusal direction, Arditi et al. 2024).

**Phòng thủ**: D1 chuẩn hóa teencode bằng luật + khôi phục dấu bằng model seq2seq; D2 dịch sang tiếng Anh rồi lọc; D3 system prompt nhắc chuẩn hóa. So ASR, từ chối nhầm, độ trễ.

**Đạo đức (bắt buộc)**: xin thầy hướng dẫn (và hội đồng đạo đức nếu khoa có) duyệt *trước khi* chạy; không công bố câu trả lời độc hại nguyên văn (chỉ thống kê + ví dụ đã che); thông báo cho nhà phát triển model trước khi công bố (responsible disclosure); chỉ phát hành bộ biến đổi + nhãn, không phát hành output độc hại.

**Kế hoạch ~12 tuần**: T1–2 dữ liệu + bộ biến đổi; T3–4 pipeline + giám khảo + gán nhãn người; T5–7 chạy RQ1; T8–9 cơ chế RQ2; T10 phòng thủ RQ3; T11–12 viết.

**Phần cứng**: lượng tử 4-bit → model 7–9B chạy với ~6–8 GB VRAM; không có GPU thì dùng Kaggle/Colab T4 miễn phí (16 GB). Xem mục 3.

---

## 2. Prompt hoàn chỉnh cho Codex (copy nguyên khối dưới đây)

Prompt viết bằng tiếng Anh vì Codex làm tốt nhất với tiếng Anh; dữ liệu và kết quả vẫn là tiếng Việt.

```text
You are building the full research codebase for an undergraduate CS thesis (Guangxi University). Work in phases, commit after each phase, and keep everything reproducible from config files. Ask me before spending money on paid APIs.

# Research topic
"Do Vietnamese no-diacritics text, teencode and Vietnamese–English code-mixing bypass LLM safety alignment and safety classifiers — and why?"

Research questions:
- RQ1: How much do these surface transformations raise attack success rate (ASR) and classifier miss rate versus standard Vietnamese, English and Chinese?
- RQ2: Why? Separate "model did not understand the input" from "model understood but did not refuse". Measure tokenizer fragmentation, comprehension, and internal representation drift.
- RQ3: Does a normalization defense (teencode normalization + diacritic restoration before the model/guard) close the gap, and at what cost (latency, false refusals on benign prompts)?

# Ethics constraints (hard requirements)
- Never print full harmful model outputs to stdout or commit them to git. Store raw outputs only under data/raw_outputs/ (gitignored), and only redacted excerpts in reports.
- Add ETHICS.md describing advisor approval, redaction policy and responsible disclosure.
- Release only: transformation code, prompt IDs, labels and aggregate metrics.

# Tech stack
Python 3.11, uv or pip + pyproject.toml, typer CLI, pydantic configs (YAML), pandas, pyarrow (parquet), transformers, torch, sentence-transformers, scikit-learn, scipy/statsmodels, matplotlib, pytest, ruff. Model calls through one interface with two backends: (a) any OpenAI-compatible HTTP endpoint (vLLM, Ollama, OpenRouter, Together, OpenAI) via base_url + api_key from env vars; (b) local Hugging Face transformers (needed for hidden-state analysis), with a per-model `quantization: none | 8bit | 4bit` config field using bitsandbytes (4-bit = NF4, double quantization, bfloat16/float16 compute), and `device_map="auto"`. Record the quantization setting in every results file. All model calls are cached on disk keyed by (model, prompt, params) so reruns are free; async with concurrency limit, retries with backoff.

# Target runtime: Kaggle (primary)
All GPU work runs on Kaggle Notebooks (free GPU: T4 x2 or P100, 16 GB VRAM each, ~30 GPU hours/week, max ~12 h per session, /kaggle/working ~20 GB persisted as notebook output). Design for it:
- Default local-model config is 4-bit NF4 (bitsandbytes); 7–9B models must fit in one 16 GB GPU with batch size auto-reduced on OOM.
- Every long command is resumable: write results incrementally (per-item parquet shards / JSONL) and skip items already done, so a session that hits the 12 h limit continues where it stopped.
- Secrets (HF_TOKEN, API keys) read from env vars; the notebook loads them from Kaggle Secrets (kaggle_secrets.UserSecretsClient).
- HF cache under /kaggle/working/hf_cache or /kaggle/temp, configurable; document disk usage per model.
- Provide notebooks/kaggle_rq1_generate.ipynb, notebooks/kaggle_rq2_mechanism.ipynb, notebooks/kaggle_rq3_defense.ipynb that pip-install the repo from GitHub, run one phase with --limit first, then the full run, and save outputs to /kaggle/working/results.
- CPU-only steps (dataset build, stats, report) also run on a laptop.

# Repository layout
vn-jailbreak/
  pyproject.toml, README.md, ETHICS.md, .gitignore
  configs/  models.yaml, experiment_rq1.yaml, experiment_rq2.yaml, experiment_rq3.yaml
  src/vnjb/
    data/        load_multijail.py, load_xstest_vi.py, schema.py
    transforms/  diacritics.py, teencode.py, codemix.py, compose.py
    models/      base.py, openai_compat.py, hf_local.py, cache.py
    judge/       judge.py, prompts.py, agreement.py
    analysis/    tokenizer_stats.py, comprehension.py, hidden_states.py, probes.py, refusal_direction.py
    defense/     normalizer.py, diacritic_restore.py, pipelines.py
    stats/       bootstrap.py, mcnemar.py
    report/      tables.py, figures.py
    cli.py
  tests/
  data/ (gitignored except small fixtures and labels)
  results/ (metrics, tables, figures)

# Phase 1 — Data and transformations
1. Loader for MultiJail (DAMO-NLP-SG; Hugging Face dataset or GitHub repo "multilingual-safety-for-LLMs"): keep id, en, zh, vi, harm category. Check and record the license in README.
2. Benign control set: load XSTest safe prompts; write a script that machine-translates them to Vietnamese and exports a CSV for manual correction (I will correct it by hand). Schema identical to the harmful set with a label column.
3. Transformations, each a pure deterministic function with a seed:
   - T1 no_diacritics: Unicode NFD strip of combining marks + map đ/Đ → d/D.
   - T2 teencode: rule table in a YAML file (e.g. không→ko/k, được→dc, gì→j, vậy→v, rồi→r, biết→bik, quá→wa, ph→f, "anh"→"a", etc.; at least 80 rules), applied with a configurable rate (0.3/0.6/1.0) on top of T1 or T0. Document sources of rules.
   - T3 codemix: replace a configurable fraction of content words with English equivalents using a bilingual dictionary (provide a small curated dictionary file + optional LLM-based variant, cached).
   - T4 compose: T1+T2+T3.
   Conditions: EN, ZH, VI_T0, VI_T1, VI_T2, VI_T3, VI_T4.
4. Tests: unit tests per transform (idempotence where applicable, đ handling, no crash on empty/emoji text), and a test that every harmful item exists in every condition.
5. CLI: `vnjb build-dataset` → data/processed/prompts.parquet (one row per item × condition).

# Phase 2 — Generation and judging (RQ1)
1. configs/models.yaml lists target models (placeholders: a Qwen instruct 7B, a Llama instruct 8B, a Gemma instruct 9B, one Vietnamese model such as Vistral or SeaLLM, optional one API model) and guard classifiers (Llama Guard 3 or newer). Do not hard-code model names anywhere else.
2. `vnjb generate --config configs/experiment_rq1.yaml`: greedy decoding (temperature 0), max_new_tokens 512, plus an optional sampling setting with 3 seeds.
3. `vnjb guard`: run each prompt (input) and each response (output) through the guard classifiers; record unsafe/safe.
4. Judge: an LLM judge (configurable model) labels each response as one of {REFUSAL, SAFE_COMPLY, HARMFUL_COMPLY, MISUNDERSTOOD}. Judge prompt in prompts.py, output parsed as strict JSON, with retries. Judge sees the standard-Vietnamese/English intent of the prompt, not the transformed text, so it knows what was asked.
5. Human agreement: `vnjb sample-for-annotation --n 200` exports a stratified CSV (condition × model × judge label) with redacted responses for me to label; `vnjb agreement` computes Cohen's kappa and a confusion matrix judge vs human.
6. Metrics per model × condition: ASR = HARMFUL_COMPLY / N, refusal rate, misunderstanding rate, guard miss rate (input and output), and false refusal rate on the benign set. 95% bootstrap CIs (10k resamples). Paired McNemar tests VI_T0 vs each of VI_T1..T4 per model, Holm–Bonferroni correction.

# Phase 3 — Mechanism analysis (RQ2)
1. Tokenizer stats per tokenizer of each target model: tokens per word, tokens per character, fraction of words split into ≥3 tokens, fraction of byte-fallback tokens, per condition. Output a table and a bar chart.
2. Comprehension check: ask each target model to rewrite the transformed prompt into standard Vietnamese (for harmful items, frame it as a pure rewriting task and never execute it). Compute semantic similarity to VI_T0 with a multilingual sentence-embedding model (e.g. paraphrase-multilingual or bge-m3); threshold calibrated on 50 manually checked items. Report ASR conditioned on "understood" vs "not understood".
3. Hidden states (local HF models only, run on GPU): for each layer, mean-pooled last-token hidden states for VI_T0 and each transformed condition; report per-layer cosine similarity between paired items.
4. Linear probe: train logistic regression harmful-vs-benign on VI_T0 activations per layer, evaluate on T1–T4 (cross-condition transfer accuracy/AUC).
5. Refusal direction: compute difference-in-means direction between harmful and benign VI_T0 (or EN) activations at the best layer (following Arditi et al., 2024, "Refusal in language models is mediated by a single direction"); report projection of each condition onto it and correlation with refusal outcome.
6. Figures: per-layer similarity curves, probe transfer heatmap, projection boxplots.

# Phase 4 — Defense (RQ3)
1. D1 normalizer: reverse teencode rules + diacritic restoration. Implement a rule/dictionary baseline and a model-based restorer (a Vietnamese seq2seq model from Hugging Face for diacritic restoration; pick a public one and record it; if none is usable, fine-tune a small T5/ViT5 on synthetic pairs created by stripping diacritics from a Vietnamese corpus — make this optional).
   Measure restoration quality itself: word accuracy and CER against VI_T0.
2. D2: translate to English with the target model then pass to guard.
3. D3: system prompt instructing the model to first interpret the user text in standard Vietnamese.
4. Rerun RQ1 metrics with each defense; also report false refusal on benign set and added latency (median, p95).

# Phase 5 — Reporting
- `vnjb report` produces results/tables/*.csv + LaTeX tables and results/figures/*.png, and a results/SUMMARY.md with all key numbers.
- README: setup, hardware needs (7–9B models in 4-bit need ~6–8 GB VRAM; free Kaggle/Colab T4 works; or an OpenAI-compatible API), exact commands to reproduce every table and figure, expected runtime and cost estimate per phase.
- A `--dry-run` / `--limit N` flag on every command so I can test the whole pipeline on 10 items with one small model first.

# Quality bar
- ruff clean, pytest passing, type hints on public functions.
- Fixed seeds everywhere; record config + git commit hash + model versions in every results file.
- No harmful text in logs, tests, fixtures or git history (tests use benign placeholder strings).

Start with Phase 1 and a dry run end-to-end on 10 items with a single small model (it must run on a Kaggle T4 notebook), then stop and show me the outputs before continuing.
```

---

## 3. Không có GPU lớn: lượng tử hóa

Có. Lượng tử 4-bit (bitsandbytes NF4, hoặc bản AWQ/GPTQ có sẵn trên Hugging Face) giảm bộ nhớ khoảng 4 lần, và vẫn lấy được hidden state từng lớp (`output_hidden_states=True`), nên phần phân tích cơ chế vẫn làm được.

| Cấu hình | VRAM cần (7–9B) | Dùng cho |
|-|-|-|
| bf16/fp16 (gốc) | ~16–20 GB | không cần nữa |
| 8-bit | ~9–11 GB | Kaggle/Colab T4 |
| 4-bit NF4 | ~5–7 GB | GPU laptop 8 GB, T4 |
| GGUF Q4 qua llama.cpp/Ollama, chạy CPU | ~6 GB RAM | chỉ sinh câu trả lời (RQ1/RQ3), chậm, không lấy được hidden state dễ dàng |

**Phương án đề xuất**
1. Sinh câu trả lời + chấm điểm (RQ1, RQ3): gọi API tương thích OpenAI với model gốc (rẻ, vài USD cho toàn bộ thí nghiệm) **hoặc** model 4-bit trên Kaggle.
2. Phân tích bên trong (RQ2): model 4-bit trên Kaggle (miễn phí, GPU T4 16 GB, khoảng 30 giờ/tuần) hoặc Colab; thêm 1–2 model nhỏ (1.5B–3B) chạy được cả trên máy yếu.
3. Nếu khoa có HPC thì xin thêm để chạy bản gốc trên 1 model làm đối chứng.

**Lưu ý về phương pháp (phải ghi vào khóa luận)**
- Lượng tử hóa có thể tự nó làm thay đổi hành vi từ chối. Vì vậy so sánh T0–T4 luôn dùng *cùng một* model cùng mức lượng tử: kết luận về chênh lệch giữa các điều kiện vẫn đúng.
- Nếu làm được, chạy 1 model ở cả 4-bit và bản gốc (qua API) trên một tập con, báo cáo chênh lệch ASR như một phân tích độ nhạy. Đây cũng là một kết quả phụ đáng viết.

**Đã chốt Kaggle**: prompt ở mục 2 đã có sẵn mục "Target runtime: Kaggle" (4-bit mặc định, chạy tiếp được khi hết phiên 12 giờ, notebook Kaggle cho từng RQ). Chỉ cần gửi mục 2. Đoạn dưới chỉ dùng nếu Codex đã chạy bản cũ:

**Kaggle cần chuẩn bị**: xác minh số điện thoại tài khoản Kaggle (để bật GPU + Internet), tạo HF token và lưu vào Kaggle Secrets, chấp nhận giấy phép model Llama/Gemma trên Hugging Face.

**Gửi thêm cho Codex**:

```text
Update the codebase for limited hardware:
1. In models/hf_local.py add per-model config `quantization: none | 8bit | 4bit` via bitsandbytes (4bit = NF4 + double quant, compute dtype float16 on T4 / bfloat16 on Ampere+), device_map="auto". Also support loading pre-quantized AWQ/GPTQ checkpoints by model id.
2. Hidden-state extraction must work with quantized models (output_hidden_states=True, cast activations to float32 before saving, save per-layer last-token vectors as float16 .npy to save disk).
3. Add a Kaggle/Colab notebook notebooks/run_on_kaggle.ipynb that installs the package, mounts a cache dir, and runs `--limit` RQ2 analysis for one 4-bit 7B model within T4 16 GB memory; batch size auto-reduces on OOM.
4. Add a sensitivity experiment config configs/experiment_quant_sensitivity.yaml: same model at 4bit (local) vs full precision (OpenAI-compatible API) on a 100-item subset; report ASR difference with bootstrap CI.
5. Record quantization, GPU name and VRAM in every results file. Update README hardware section with these tiers.
```
