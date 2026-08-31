# LLM-Extracted Linguistic Features for Earnings-Event Alpha

## Bài toán

Earnings call transcript chứa thông tin định tính (giọng điệu, mức độ hedging, tính cụ
thể của guidance) mà feature giá/fundamental truyền thống không nắm được. Dự án kiểm
định giả thuyết: **feature ngôn ngữ do LLM trích xuất từ transcript có bổ sung tín hiệu
dự báo lợi nhuận sau earnings, ngoài các feature giá/fundamental (momentum, realized
volatility, EPS surprise, volume z-score) hay không.**

Đây là một nghiên cứu định lượng end-to-end, không phải demo — có cổng chi phí trước khi
gọi API trả phí, kiểm định thống kê đúng chuẩn time-series, và báo cáo trung thực kể cả
khi kết quả là "không có bằng chứng".

## Kiến trúc pipeline (7 phase)

| Phase | Nội dung |
|---|---|
| 1 | Thu thập giá lịch sử + lịch earnings (Yahoo Finance) |
| 2 | Crawl/scrape transcript (Motley Fool) + fallback dataset công khai, tách Prepared Remarks / Q&A |
| 3 | Xây feature giá (momentum, volatility, volume z-score) + nhãn `fwd_return_5d`, audit no-look-ahead |
| 4 | Trích xuất feature ngôn ngữ bằng LLM (Gemini, self-consistency N=3), có cache + cổng xác nhận chi phí |
| 5 | Train baseline (giá) vs augmented (giá + LLM) — XGBoost + Ridge, walk-forward |
| 6 | Đánh giá: IC/AUC/Sharpe, bootstrap CI, SHAP, robustness, power analysis |
| 7 | Render research note tự động từ kết quả Phase 6 |

## Các điểm nhấn phương pháp luận

Đây là phần thể hiện rõ nhất tư duy Quant Research trong dự án — mỗi mục dưới đây từng
là một lỗ hổng thật được phát hiện và sửa, không phải thiết kế sẵn từ đầu:

- **Purge/embargo giữa train/test**: loại event train có ngày công bố nằm trong vùng
  đệm (7 ngày) trước quý test, tránh nhãn `fwd_return_5d` rò rỉ qua ranh giới fold.
- **Cross-sectional IC**: tính Spearman IC theo từng quý rồi lấy trung bình, thay vì gộp
  toàn bộ event lại — vì các event cùng quý chia sẻ cùng cú sốc thị trường, không độc lập.
- **Block bootstrap theo quý**: resample cả cụm quý thay vì từng event rời rạc, giữ đúng
  cấu trúc phụ thuộc khi tính CI.
- **Transaction cost**: Sharpe được báo cáo cả gross và net-of-cost (10bps round-trip),
  không phải backtest frictionless.
- **Minimum Detectable Effect (power analysis)**: mỗi kết luận "không significant" đi
  kèm ngưỡng hiệu ứng nhỏ nhất mà mẫu dữ liệu thực sự có khả năng phát hiện — tránh diễn
  giải sai "không có bằng chứng" thành "không có hiệu ứng".
- **Cổng chi phí LLM**: mọi lệnh gọi API trả phí đều có dry-run ước tính số request/chi
  phí (tính đến cache) và yêu cầu xác nhận thủ công trước khi chạy thật.
- **Không random split**: toàn bộ đánh giá dùng walk-forward (expanding window), không
  có chỗ nào dùng random train/test split cho dữ liệu time-series.

## Kết quả (universe 38 ticker, 8 quý, 192 event)

| Metric | Baseline | Augmented | Delta |
|---|---|---|---|
| IC (Spearman, cross-sectional) | 0.0181 | 0.0062 | -0.0118 |
| AUC | 0.5114 | 0.5495 | +0.0380 |
| Long-short Sharpe (gross) | 0.0266 | 0.0457 | +0.0191 |
| Long-short Sharpe (net 10bps) | 0.0091 | 0.0242 | +0.0151 |

- 95% CI của Delta IC: `[-0.123, 0.079]` → **không significant**.
- Minimum detectable effect (power 80%): `0.144`, trong khi Delta IC quan sát được chỉ
  `0.012` → mẫu hiện tại **thiếu sức mạnh thống kê** để phân biệt hiệu ứng thật với
  nhiễu ở quy mô này, chưa hẳn là "không có hiệu ứng".
- SHAP: `qa_section_tone_score` là feature LLM quan trọng nhất, nhưng đứng cạnh các
  feature giá cơ bản (`realized_vol_20d`, `momentum_5d`) chứ không vượt trội.

**Kết luận trung thực:** với prompt v1 và quy mô dữ liệu hiện tại, chưa có bằng chứng
đáng tin cậy rằng feature ngôn ngữ từ LLM bổ sung alpha có ý nghĩa thống kê — và nguyên
nhân nhiều khả năng là thiếu dữ liệu (power thấp) hơn là hiệu ứng thực sự bằng 0.

## Tech stack

Python · pandas/scikit-learn/XGBoost · Gemini API (raw REST, self-consistency) ·
SHAP · scipy (bootstrap, power analysis) · pytest (157 test, chạy offline hoàn toàn
bằng fixture/synthetic data, không gọi API khi test).

## Hạn chế đã biết

- Universe 38 ticker / 8 quý vẫn là mẫu nhỏ theo chuẩn quant research.
- Transcript coverage 63.5% (Motley Fool không có transcript cho mọi ticker/quý).
- Net-of-cost Sharpe dùng cost cố định theo bps, chưa mô hình hóa market impact hay
  thanh khoản bất thường quanh ngày công bố earnings.
- LLM extraction có biến thiên run-to-run, giảm bớt nhờ self-consistency N=3 nhưng
  không loại bỏ hoàn toàn.

Chi tiết setup/vận hành từng phase: xem [README.md](README.md).
