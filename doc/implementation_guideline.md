# Implementation Guideline — LLM-Extracted Linguistic Features for Earnings-Event Alpha

**Mục đích tài liệu:** hướng dẫn agent triển khai end-to-end pipeline nghiên cứu, từ thu thập dữ liệu đến báo cáo kết quả. Agent thực thi tuần tự theo Phase; mỗi Phase có: mục tiêu, input/output, tech-stack, technical requirement, và tiêu chí hoàn thành (Definition of Done - DoD).

---

## 0. Tổng quan kiến trúc & Tech Stack

**Ngôn ngữ:** Python 3.10+

**Thư viện chính:**

| Nhóm | Thư viện | Vai trò |
|---|---|---|
| Data | `yfinance`, `pandas`, `numpy` | Giá OHLCV, xử lý bảng |
| Scraping/Text | `requests`, `beautifulsoup4`, `trafilatura` | Lấy transcript |
| LLM | `anthropic` SDK (Claude API) | Trích xuất feature từ text |
| ML | `scikit-learn`, `xgboost`, `shap` | Model baseline/augmented + feature importance |
| Backtest/Stats | `scipy`, `statsmodels`, `arch` (nếu cần) | Kiểm định thống kê, bootstrap |
| Orchestration | `dvc` hoặc đơn giản là script + `Makefile` | Reproducibility pipeline |
| Storage | Parquet files (`pyarrow`) — không cần DB cho quy mô nhỏ | Lưu trung gian |
| Config | `pydantic` + file `.yaml` | Quản lý tham số, tránh hard-code |
| Testing | `pytest` | Unit test cho các hàm tính feature/label |

**Nguyên tắc bắt buộc xuyên suốt (agent phải tuân thủ ở MỌI phase):**
1. **No look-ahead bias**: mọi feature tại thời điểm `t` chỉ được dùng dữ liệu có sẵn ≤ `t`. Timestamp hoá rõ ràng mọi record (`data_available_at`).
2. **Reproducibility**: seed cố định, prompt cố định (versioned), log lại config mỗi lần chạy.
3. **Separation of concerns**: tách rõ 3 tầng — `data/` (raw), `features/` (derived), `models/` (train/eval). Không được ghi đè raw data.
4. **Walk-forward only**: không bao giờ dùng random train/test split cho time-series.

### Cấu trúc thư mục chuẩn

```
project/
├── config/
│   └── config.yaml
├── data/
│   ├── raw/              # giá, transcript thô — immutable
│   └── processed/        # đã align theo event window
├── src/
│   ├── data_collection/
│   ├── feature_extraction_llm/
│   ├── feature_engineering_price/
│   ├── models/
│   ├── evaluation/
│   └── utils/
├── notebooks/            # phân tích/visualize cuối cùng
├── tests/
├── reports/              # output báo cáo
└── README.md
```

---

## Luồng hoạt động tổng thể (Data Flow)

```mermaid
flowchart TD
    A[Earnings Calendar API] --> B[Xác định event window mỗi cổ phiếu-quý]
    C[yfinance OHLCV] --> D[Feature giá: momentum, volatility, EPS surprise]
    E[Transcript scraping] --> F[LLM Feature Extraction<br/>prepared remarks vs Q&A]
    B --> D
    B --> F
    D --> G[Baseline Feature Set]
    F --> H[LLM Feature Set]
    G --> I[Baseline Model<br/>Walk-forward XGBoost/Ridge]
    G --> J[Augmented Model<br/>Baseline + LLM features]
    H --> J
    I --> K[Evaluation: IC, Sharpe, AUC]
    J --> K
    K --> L[Statistical Significance Test<br/>Bootstrap CI on IC delta]
    L --> M[SHAP Analysis]
    M --> N[Report + Notebook]
```

---

## Phase 1 — Data Collection

**Mục tiêu:** thu thập giá và metadata earnings cho universe cổ phiếu.

**Input:** danh sách ticker (config), khoảng thời gian (VD 8 quý gần nhất).

**Output:**
- `data/raw/prices/{ticker}.parquet` — OHLCV daily
- `data/raw/earnings_calendar.parquet` — ngày công bố earnings, EPS actual/consensus

**Technical requirement:**
- Dùng `yfinance.download()` cho giá; dùng `yfinance.Ticker(ticker).earnings_dates` hoặc Nasdaq API cho lịch earnings.
- Ghi rõ cột `announcement_time` (before market open / after market close) — quyết định event window T+0 hay T+1.
- Retry + rate-limit handling (exponential backoff) khi gọi API hàng loạt.
- Validate: loại bỏ ticker thiếu dữ liệu >5% khoảng thời gian yêu cầu.

**DoD:** dataset giá đầy đủ cho ≥90% ticker trong universe; unit test kiểm tra không có duplicate ngày, không có gap bất thường.

---

## Phase 2 — Transcript Collection

**Mục tiêu:** thu thập earnings call transcript, tách phần Prepared Remarks / Q&A.

**Output:** `data/raw/transcripts/{ticker}_{quarter}.json` với schema:
```json
{
  "ticker": "...", "quarter": "...", "call_date": "...",
  "prepared_remarks": "...", "qa_section": "..."
}
```

**Technical requirement:**
- Nguồn: Motley Fool free transcript pages / dataset có sẵn (HuggingFace/Kaggle) làm fallback nếu scrape bị chặn.
- Parser tách 2 phần dựa trên marker chuẩn (thường có heading "Questions & Answers" trong transcript) — viết regex/heuristic riêng, có unit test với ≥5 mẫu transcript khác định dạng.
- Lưu **raw HTML/text gốc** song song với bản đã parse để truy vết lỗi.
- Gắn `scrape_timestamp` để đảm bảo transcript được lấy sau ngày công bố thật (audit look-ahead).

**DoD:** ≥80% transcript trong universe được parse thành công với cả 2 phần; các transcript lỗi được log riêng, không âm thầm bỏ qua.

---

## Phase 3 — Price-based Feature Engineering (Baseline)

**Mục tiêu:** tạo feature truyền thống làm baseline.

**Features tối thiểu:**
- `momentum_5d`, `momentum_20d`, `momentum_60d` (return trước ngày earnings)
- `realized_vol_20d`
- `eps_surprise = (actual - consensus) / |consensus|`
- `volume_zscore` quanh event window
- `pre_earnings_iv_skew` (optional, nếu có options data — có thể bỏ qua nếu không có nguồn free)

**Label (target):**
- `fwd_return_1d`, `fwd_return_5d` sau ngày công bố (theo đúng announcement_time để không lệch ngày)

**Technical requirement:**
- Toàn bộ feature phải có timestamp `as_of_date` ≤ ngày earnings.
- Chuẩn hoá bằng cross-sectional rank hoặc z-score theo từng ngày (tránh scale bias giữa các cổ phiếu).

**DoD:** bảng feature + label hoàn chỉnh, không NaN quan trọng, kiểm tra bằng `pandas.DataFrame.info()` + test coverage cho hàm tính từng feature.

---

## Phase 4 — LLM Feature Extraction

**Mục tiêu:** trích xuất đặc trưng ngôn ngữ có cấu trúc từ transcript.

**Prompt design (cố định, versioned trong `config/prompts/v1.yaml`):**
- Input: `prepared_remarks` và `qa_section` riêng biệt (2 lần gọi/transcript).
- Output bắt buộc là JSON schema cố định, ví dụ:
```json
{
  "guidance_specificity": 1-5,
  "hedging_ratio": 0.0-1.0,
  "tone_score": -1.0 to 1.0,
  "topic_flags": {"macro_risk": bool, "competitive_pressure": bool, "cost_inflation": bool}
}
```
- Model call: `claude-sonnet-4-6` qua Anthropic API (Python SDK `anthropic.Anthropic().messages.create(...)`), `temperature` thấp (0-0.3) để giảm nhiễu, nhưng **vẫn chạy self-consistency N=3 lần** và lấy trung bình/majority vote cho từng field.

**Technical requirement:**
- **Prompt phải được cố định TRƯỚC khi chạy full backtest** — mọi thử nghiệm/tinh chỉnh prompt chỉ được thực hiện trên tập dev tách riêng (~10-15% mẫu), không đụng vào tập test cuối.
- Bắt lỗi JSON malformed (retry với instruction nhắc lại format).
- Cache kết quả theo `(ticker, quarter, prompt_version)` — tránh gọi lại API tốn phí khi re-run pipeline.
- Đo và log **variance giữa các lần self-consistency** làm chỉ số độ tin cậy của feature.

**DoD:** feature JSON cho ≥95% transcript đã parse ở Phase 2; báo cáo riêng về variance/độ ổn định của từng field.

---

## Phase 5 — Model Training (Baseline vs Augmented)

**Mục tiêu:** huấn luyện và so sánh 2 mô hình trên cùng điều kiện.

**Thiết kế thực nghiệm:**
- **Baseline model:** chỉ dùng feature Phase 3.
- **Augmented model:** feature Phase 3 + Phase 4.
- Cùng: split walk-forward (train quý ≤ t-1, test quý t, rolling), cùng thuật toán, cùng grid hyperparameter search (`GridSearchCV` với `TimeSeriesSplit`), cùng random seed.
- Thuật toán đề xuất: XGBoost classifier (dự đoán direction) + Ridge regression (dự đoán magnitude) — chạy song song, báo cáo cả hai.

**Technical requirement:**
- Không fit scaler/encoder trên toàn bộ dataset — fit trên train fold, transform trên test fold (tránh leakage).
- Lưu lại toàn bộ predictions per fold để tính metric tổng hợp sau.

**DoD:** 2 bộ predictions (baseline, augmented) đầy đủ trên toàn bộ test folds, versioned theo run ID.

---

## Phase 6 — Evaluation & Statistical Testing

**Mục tiêu:** đo increment và kiểm định ý nghĩa thống kê.

**Metrics:**
- Information Coefficient (Spearman rank correlation giữa predicted score và forward return).
- AUC / accuracy (nếu classification).
- Long-short portfolio Sharpe ratio (top/bottom quintile theo prediction).
- **Delta IC (augmented − baseline)** — chỉ số chính trả lời câu hỏi nghiên cứu.

**Technical requirement:**
- Bootstrap resampling (≥1000 lần) trên các event để tính confidence interval của Delta IC → xác định có ý nghĩa thống kê hay chỉ là noise.
- SHAP values trên augmented model để xác định feature LLM nào đóng góp nhiều, đối chiếu tính hợp lý kinh tế.
- Robustness check: lặp lại evaluation loại trừ outlier events (VD: earnings có biến động >3 std) để xem kết luận có bền vững không.

**DoD:** bảng so sánh metric đầy đủ + confidence interval; biểu đồ SHAP; kết luận rõ ràng "có/không có ý nghĩa thống kê" kèm giới hạn mẫu.

---

## Phase 7 — Reporting

**Output:**
- `notebooks/final_analysis.ipynb`: biểu đồ IC theo thời gian, so sánh baseline vs augmented, SHAP plot.
- `reports/research_note.md` (2-4 trang) theo format: Hypothesis → Method → Data → Result → Limitation → Next steps.
- `README.md` cấp root: cách chạy lại toàn bộ pipeline (`make all` hoặc script tuần tự), yêu cầu API key setup.

**Technical requirement:** báo cáo phải nêu rõ giới hạn (universe nhỏ, biến thiên LLM output, chi phí/độ trễ khi scale production) — không overclaim kết quả.

---

## Testing & Validation Checklist (áp dụng xuyên suốt)

- [ ] Không có feature nào dùng dữ liệu tương lai (audit bằng script kiểm tra timestamp)
- [ ] Prompt version được lock trước khi chạy final run
- [ ] Walk-forward split, không random split
- [ ] Cache LLM calls để tránh gọi trùng
- [ ] Unit test cho: parser transcript, feature giá, hàm tính IC
- [ ] Log config (seed, prompt version, model params) cho mỗi run — lưu vào `runs/{run_id}/config.json`

---

## Rủi ro kỹ thuật cần agent chủ động cảnh báo nếu gặp

1. Transcript scrape bị chặn/rate-limit → fallback sang dataset tĩnh.
2. LLM output không đúng JSON schema → retry logic, không được tự ý "sửa" dữ liệu để fit schema.
3. Universe quá nhỏ sau khi lọc dữ liệu thiếu → cảnh báo trước khi train model, không âm thầm chạy tiếp với sample size không đủ ý nghĩa.
4. Chi phí API vượt ngưỡng dự kiến do self-consistency N=3 × 2 section × số transcript → estimate cost trước khi chạy full batch, báo cáo lại trước khi tiếp tục.
