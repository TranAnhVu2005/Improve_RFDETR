# evaluation: Hướng dẫn đánh giá chuẩn COCO

Thư mục này chứa script đánh giá chính thức [`common_evaluate.py`](common_evaluate.py) cùng các adapter khôi phục module ([`rfdetr_custom_inference.py`](rfdetr_custom_inference.py) cho v1 QAR/IQCM, [`rfdetr_v2_inference.py`](rfdetr_v2_inference.py) cho v2 AFPN/ASPP/EGM/MFA), file cấu hình mặc định [`models_config.json`](models_config.json) và thư mục [`profiles/`](profiles/) (`v1/` và `v2/`).

> **Lưu ý lưu trữ**: Toàn bộ kết quả đánh giá đã hoàn tất (7 run v1 và 10 run v2) đã được chuyển sang [`../experiments/`](../experiments/) để tách biệt mã nguồn và dữ liệu kết quả.

## Protocol & Môi trường chuẩn

- **Protocol**: `common-coco-v7-640-b1` (`pycocotools.COCOeval`, `conf=0.0`, `max_det=100`, `imgsz=640`, `batch=1`, operating point `conf=0.55` / `IoU=0.50`).
- **Dữ liệu**: `/vol/datasets/completed-project-5/coco` trên Modal Volume `rfdetr-storage` (**1.481 ảnh test**, **32 lớp**).
- **Dependencies**: `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `transformers>=5.1` (Python 3.11 trên Modal).
- **Giới hạn**: Script xuất metric COCO và per-class CSV, **không** xuất confusion matrix. Nếu cần confusion matrix theo protocol nghiên cứu (`conf=0.01`, IoU step `0.05`), chạy script đánh giá riêng của nhóm.

## Cách chạy đánh giá

Chạy từ thư mục gốc của repo trong PowerShell:

```powershell
# Đánh giá 1 model theo profile JSON (chọn file trong evaluation/profiles/v1/ hoặc v2/)
modal run .\evaluation\common_evaluate.py::evaluate_single --model-name RFDETR_Medium --config-path .\evaluation\profiles\v1\scu_only.json

# Đánh giá tất cả model có enabled=true trong evaluation/models_config.json
modal run .\evaluation\common_evaluate.py::evaluate_my_models

# Chạy trên máy local (khi đã có dataset và checkpoint local)
python .\evaluation\common_evaluate.py --data-dir <COCO_DATASET_DIR> --models RFDETR_Medium --device cuda:0

# Gộp nhiều file result_<model>.json thành bảng/biểu đồ tổng hợp
python .\evaluation\common_evaluate.py --merge-dir <THU_MUC_KET_QUA> --output-dir <THU_MUC_BAO_CAO>
```

Nếu tải dataset từ Roboflow, cấu hình `ROBOFLOW_API_KEY` qua biến môi trường hoặc `evaluation/.env` (tạo từ `.env.example`, không commit `.env`).

## Phân tích & Kiểm định sau đánh giá

Sau khi có `result_RFDETR_Medium.json` và `RFDETR_Medium_coco_predictions.json.gz`, dùng bộ công cụ trong [`.agents/skills/rfdetr-arch-research/scripts/`](../.agents/skills/rfdetr-arch-research/scripts/) để chẩn đoán lớp yếu (`compare_results.py`) và tính khoảng tin cậy 95% CI (`paired_bootstrap.py`). Không tuyên bố cải thiện chỉ dựa trên 1 seed hoặc khi `|ΔmAP50-95| < 0.003`.
