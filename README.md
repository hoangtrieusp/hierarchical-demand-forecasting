# Hierarchical Demand Forecasting

Module dự báo nhu cầu bán hàng thời trang đa tầng có tính nhất quán phân cấp (`Total → Category → Category_Channel → SPU → SPU_WH`, 941 chuỗi thời gian, chân trời 28 ngày), hỗ trợ dự báo khoảng tin cậy `80%` và sản phẩm mới 0 ngày lịch sử, chạy hoàn toàn trên **CPU** (`6.5 MB` bundle, không cần GPU).

## 1. Liên kết trong hệ thống tổng thể

Repo này là **dịch vụ AI độc lập** phục vụ bài toán dự báo nhu cầu cho hệ thống thương mại điện tử thời trang đa kênh:

- **Triển khai suy luận (Inference)**: Chạy trên **Hugging Face Spaces Free** (`2 vCPU`, `16 GB RAM`) bằng CPU thuần (`LightGBM` + `scikit-learn`), suy luận batch toàn bộ 941 chuỗi × 28 ngày trong `0.40 s`, truy vấn sản phẩm mới đơn lẻ `36.95 ms`.
- **Dung lượng gọn nhẹ**: Tổng dung lượng bộ trọng số `artifacts/model_bundle_v1/` chỉ `6.52 MB` (`< 40 MB`).
- **Tái sử dụng vector đa phương thức**: Nhánh dự báo sản phẩm mới (`DualKRR`) đọc trực tiếp vector ảnh `emb_wise50` và `emb_silhouette` (`768` chiều) từ repo tìm kiếm đa phương thức.
- **Nguồn dữ liệu đầu vào**: Đọc ở chế độ chỉ đọc (read-only) từ các bảng snapshot đơn hàng, tồn kho và phễu truy cập đã chuẩn hóa (`540` ngày, `300` SPU, `2` kho, `4` kênh bán).

## 2. Kiến trúc mô hình

Hệ thống dùng kiến trúc **LightGBM Regime-Split + Bottom-Up Reconciliation + DualKRR Cold-Start**:

1. **Mô hình chính (`LightGBM Poisson + Quantile`)**: Tách 2 chế độ **Macro** (`140` cây) và **SPU** (`160` cây), dùng hàm mất mát **Canonical Poisson** kết hợp **Per-Series Dynamic Scaling (`init_score = log(s_i)`)** cho dự báo điểm (`y_hat`), kèm 3 mô hình **Quantile** (`q10`, `q50`, `q90`) có sắp xếp chống cắt chéo.
2. **Tiền xử lý & 48 đặc trưng dừng**: Chuẩn hóa mốc ngày `wall_clock_date`, khôi phục nhu cầu bị cắt cụt khi đứt size/hết tồn (**CNB-style Stockout Uncensoring**, trần `2.5x`), tách lag sạch ngày không khuyến mãi, trọng số mẫu **Seasonal-Recency + YoY + IPW**, kết hợp tỷ lệ phễu traffic toàn sàn và lịch bán lẻ Việt Nam (Tết, ngày đôi 9.9/11.11/12.12).
3. **Đối soát phân cấp 5 tầng (`Bottom-Up`)**: Cộng dồn `SPU_WH (600) → SPU (300) → Category (8) → Total (1)` và phân bổ `Category_Channel (32)` theo cùng vector tỷ trọng kênh (`_ch_share`), đảm bảo sai số cộng dồn `1.3e-13` và `0` cắt chéo phân vị.
4. **Nhánh sản phẩm mới 0 ngày (`DualKRR`)**: `KernelRidge (RBF, alpha=1.5)` ghép `emb_wise50 (0.65)` + `emb_silhouette (0.35)` + `log_list_price` + `category_id`, điều biến theo mùa vụ ngày trong tuần của danh mục.

### Tóm tắt kết quả đánh giá

Đánh giá trên manifest đóng băng `configs/eval_manifest_v1.json` (5 fold CV mở rộng và 1 tập khóa `final_holdout`: `2026-11-14 → 2026-12-11`), đối chứng với mốc mùa vụ `M0_SeasonalNaive7_BottomUp`:

| Tác vụ / Tập kiểm thử | Kết quả đạt được | Thời gian chạy CPU |
| :--- | :--- | :--- |
| 5-Fold CV (`cv1..cv5`, 941 chuỗi) | `CSS = +0.1209`, `Coh = 5.1e-13` | `~65 s` / fold |
| Final Holdout — Warm-Start (28 ngày) | `CSS = +0.1878`, `Peak WAPE = 59.48%` (M0: `70.10%`), `HLN-DM p = 4.99e-05` | `0.40 s` (batch) |
| Final Holdout — 5 tầng WAPE | `Total 26.24%`, `Category 43.37%`, `Cat_Channel 70.39%`, `SPU 117.04%`, `SPU_WH 136.47%` | Gộp trong batch |
| Final Holdout — Cold-Start 0 ngày (30 SPU) | `CSS = +0.1758`, riêng Suite E thắng M0 `+0.046` | `36.95 ms` / SPU |

## 3. Cấu trúc thư mục

```text
hierarchical-demand-forecasting/
├── src/hierarchical_forecast/
│   ├── config.py                      # Đường dẫn cấu hình và hằng số
│   ├── data/                          # canonical.py, uncensoring.py
│   ├── features/                      # calendar_vn.py, feature_catalog_v1.py, builder.py
│   ├── models/                        # lgbm_engine.py, cold_start_krr.py, production_bundle.py, baselines.py
│   ├── reconciliation/                # bottom_up.py (đối soát 5 tầng)
│   └── eval/                          # manifest.py, metrics.py, registry.py
├── scripts/
│   └── train.py                       # Train full 540 ngày, xuất bundle & nghiệm thu CPU
├── tests/                             # Unit test chống leakage, metric & đối soát
├── artifacts/
│   ├── round1..5_*_report.json        # Kết quả benchmark các vòng đánh giá
│   ├── training_report_v1.json        # Báo cáo nghiệm thu bundle bản chốt
│   └── model_bundle_v1/               # Trọng số mô hình 6.52 MB (được ignore khỏi Git)
├── configs/eval_manifest_v1.json      # Manifest 5 fold CV, holdout và 30 SPU cold-start
└── pyproject.toml
```

## 4. Hướng dẫn cài đặt và chạy lại

### Yêu cầu môi trường
- Python `3.12` và [uv](https://docs.astral.sh/uv/).
- Chỉ cần CPU (`polars`, `numpy`, `scipy`, `lightgbm`, `scikit-learn`, `joblib`, `duckdb`, `pyarrow`, `pandas`).

### Bước 1: Cài đặt thư viện
```bash
git clone https://github.com/hoangtrieusp/hierarchical-demand-forecasting.git
cd hierarchical-demand-forecasting
uv sync --python 3.12 --extra dev
```

### Bước 2: Tải bộ trọng số mô hình (`v1.0.0`) hoặc tự huấn luyện lại
Bộ trọng số `artifacts/model_bundle_v1/` (`6.52 MB`) được lưu tại [Hugging Face Hub (`Ty-one/hierarchical-demand-forecasting`)](https://huggingface.co/Ty-one/hierarchical-demand-forecasting) và bản sao tại [GitHub Release `v1.0.0`](https://github.com/hoangtrieusp/hierarchical-demand-forecasting/releases/tag/v1.0.0).

Tải nhanh từ Hugging Face Hub:
```bash
uv run hf download Ty-one/hierarchical-demand-forecasting --include "artifacts/model_bundle_v1/*" --local-dir .
```

Hoặc tải từ GitHub Release bằng GitHub CLI (`gh`):
```bash
gh release download v1.0.0 -R hoangtrieusp/hierarchical-demand-forecasting -D artifacts/model_bundle_v1
```

Hoặc huấn luyện lại từ đầu (hoặc chỉ xác thực bundle đã tải):
```bash
uv run python scripts/train.py
uv run python scripts/train.py --verify-only
```

### Bước 3: Chạy thử suy luận bằng Python
```python
from datetime import date
from pathlib import Path
import polars as pl
from hierarchical_forecast.models.production_bundle import (
    load_production_bundle,
    predict_batch_with_bundle,
)

bundle = load_production_bundle(Path("artifacts/model_bundle_v1"))
hier = pl.read_parquet("data/canonical/hierarchy_panel_941.parquet")
funnel = pl.read_parquet("data/canonical/global_macro_funnel.parquet")
prod_dim = pl.read_parquet("data/canonical/product_dim.parquet")

fc = predict_batch_with_bundle(bundle, hier, funnel, prod_dim, origin_date=date(2026, 12, 11), horizon=28)
print(fc.filter(pl.col("level") == "Total").head(5))
```

### Bước 4: Kiểm thử nhanh (Windows PowerShell)
```powershell
$env:PYTHONUTF8=1
.venv\Scripts\pytest.exe -q
```
