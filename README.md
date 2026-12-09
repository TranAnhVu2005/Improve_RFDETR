# RF-DETR cho nhận diện nguyên liệu nấu ăn (`TSV2026-122`)

Nghiên cứu cải tiến mô hình **RF-DETR-Medium** (`rfdetr==1.11.2`) phục vụ bài toán nhận diện nguyên liệu thực phẩm thô từ hình ảnh, làm đầu vào cho hệ thống gợi ý công thức nấu ăn truyền thống khu vực Đồng bằng sông Cửu Long.

## Cấu trúc dự án

- [`docs/`](docs/): Hồ sơ đề tài ([`docs/proposal/`](docs/proposal/)), báo cáo tổng kết ([`docs/report/BaoCaoNCKH.docx`](docs/report/BaoCaoNCKH.docx)), protocol chuẩn ([`docs/PROJECT_PROTOCOL.md`](docs/PROJECT_PROTOCOL.md)) và nhật ký thực nghiệm ([`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)).
- [`papers/`](papers/): Bài báo khoa học đã phân loại theo nhóm (`01_core_detr`, `02_implemented_methods`, `03_reference_or_rejected`) và bản đồ tra cứu [`papers/INDEX.md`](papers/INDEX.md).
- [`train_model/`](train_model/): Mã nguồn huấn luyện trên Modal (`modal_train.py`, `train_baseline.py`, `train_improve_v1.py`, `train_improve_v2.py`).
- [`config/`](config/): Cấu hình YAML cho baseline, nhánh v1 và nhánh v2.
- [`Common_Evaluate/`](Common_Evaluate/): Script đánh giá COCO chuẩn (`common_evaluate.py`) và các profile JSON ([`Common_Evaluate/README.md`](Common_Evaluate/README.md)).
- [`experiments/`](experiments/): Toàn bộ kết quả đánh giá đã lưu trữ cho nhánh [`v1`](experiments/v1/) và [`v2`](experiments/v2/).
- `artifacts/`: Lưu trữ file checkpoint cục bộ nặng (được git-ignore).
- [`.agents/skills/rfdetr-arch-research/`](.agents/skills/rfdetr-arch-research/SKILL.md): Bộ skill quy trình nghiên cứu, công cụ chẩn đoán (`compare_results.py`) và kiểm định thống kê (`paired_bootstrap.py`).

## Protocol cố định

- **Dataset**: Roboflow `nckhcict2025/completed-project/v5`, 32 lớp (`1=beef` .. `32=tomato`), **14.810 ảnh / 38.010 BBox** chia **70/20/10** (`10.353 Train / 2.976 Val / 1.481 Test`).
- **Môi trường & Siêu tham số**: `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `640×640`, GPU `NVIDIA A100` (Modal), `epochs=80`, `early_stopping patience=10`, `seed=42`, `batch_size=16`.
- **Đánh giá**: `common-coco-v7-640-b1` trên tập Test 1.481 ảnh qua `Common_Evaluate/common_evaluate.py`. Chi tiết quy tắc xem tại [`docs/PROJECT_PROTOCOL.md`](docs/PROJECT_PROTOCOL.md).

## Hướng dẫn chạy trên Modal

### 1. Huấn luyện

```powershell
# Baseline
modal run --detach .\train_model\modal_train.py --mode baseline --config-path /workspace/config/rfdetr_baseline.yaml

# Nhánh cải tiến v1 (thay <config>.yaml bằng file ablation tương ứng trong config/)
modal run --detach .\train_model\modal_train.py --mode improve --config-path /workspace/config/<config_v1>.yaml

# Nhánh cải tiến v2 (thay <config>.yaml bằng file ablation tương ứng trong config/)
modal run --detach .\train_model\modal_train.py --mode improve_v2 --config-path /workspace/config/<config_v2>.yaml
```

> Lưu ý: `--detach` giúp job tiếp tục chạy trên Modal sau khi đóng terminal; kiểm tra `FunctionCall ID` và log trên Modal Dashboard. Các thí nghiệm mới cần đặt `resume: false` và thư mục `outputs` riêng trong YAML.

### 2. Đánh giá & Phân tích kết quả

```powershell
# Đánh giá checkpoint trên tập Test với profile tương ứng
modal run .\Common_Evaluate\common_evaluate.py::evaluate_single --model-name RFDETR_Medium --config-path .\Common_Evaluate\<models_config>.json

# Chẩn đoán các lớp yếu từ kết quả đã đánh giá
python -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\compare_results.py experiments\v1\scu_only\result_RFDETR_Medium.json --diagnose 8
```

Xem chi tiết bảng tổng hợp 17 thực nghiệm và chẩn đoán hiện tại tại [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
