# Project Protocol & Research Rules (`TSV2026-122`)

> **Nguồn sự thật duy nhất** cho các ràng buộc bất biến của đề tài *Gợi ý công thức nấu ăn dựa trên hình ảnh cho các món ăn truyền thống khu vực Đồng bằng sông Cửu Long* (`TSV2026-122`, Trường CNTT&TT – Đại học Cần Thơ). Quy trình triển khai chi tiết xem tại [`.agents/skills/rfdetr-arch-research/SKILL.md`](../.agents/skills/rfdetr-arch-research/SKILL.md).

## 1. Dữ liệu & Phân chia tập (Cố định)

- **Nguồn**: Roboflow `nckhcict2025/completed-project/v5` (COCO format, lưu trên Modal Volume tại `/vol/datasets/completed-project-5/coco`).
- **Số lớp**: 32 lớp nguyên liệu thô (1-based: index `1` là `beef`, index `32` là `tomato`; bỏ qua junk class 0 annotation).
- **Tổng số lượng**: **14.810 ảnh** / **38.010 bounding boxes**:
  - **Train**: 10.353 ảnh (26.317 BBox, ~70%)
  - **Valid**: 2.976 ảnh (7.782 BBox, ~20%) — dùng để theo dõi early stopping và chọn `best.pth`.
  - **Test**: 1.481 ảnh (3.911 BBox, ~10%, annotation SHA-256 `d7f69d3b...`) — **chỉ dùng cho đánh giá cuối**, tuyệt đối không dùng để chọn epoch, threshold hay hyperparameter.

## 2. Chuẩn môi trường & Huấn luyện (Standard Stack)

- **Framework & Runtime**: `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `transformers>=5.1`.
- **Hạ tầng**: Modal Cloud GPU `NVIDIA A100` (Volume `rfdetr-storage` mount tại `/vol`).
- **Siêu tham số cố định cho mọi run so sánh**:
  - Input resolution: `640 × 640`
  - Max epochs: `80`
  - Early stopping patience: `10`
  - Seed mặc định: `42` (khi kiểm chứng đa seed dùng thêm `7`, `123`)
  - Effective batch size: `16`
- **Bật/tắt kỹ thuật**: Mọi kỹ thuật cải tiến phải điều khiển qua cờ boolean trong YAML config; không tự động tắt module phụ thuộc hay fallback âm thầm khi thiếu field.

## 3. Chuẩn đánh giá & Quy tắc kết luận

- **Evaluator chính thức**: [`Common_Evaluate/common_evaluate.py`](../Common_Evaluate/common_evaluate.py) với protocol `common-coco-v7-640-b1` (`pycocotools.COCOeval`, `conf=0.0`, `max_det=100`, `imgsz=640`, `batch=1`; operating point `conf=0.55`, `IoU=0.50`).
- **Confusion Matrix**: `Common_Evaluate` chỉ xuất COCO metrics và per-class CSV; nếu cần confusion matrix theo protocol báo cáo (`conf=0.01`, IoU step `0.05`), chạy bằng script đánh giá riêng của nhóm.
- **Quy tắc tuyên bố kết quả**:
  - Không bao giờ so sánh chéo giữa các protocol khác nhau (ví dụ `v7` vs `v8`).
  - `|ΔmAP50-95| < 0.003` trên 1 seed = **chưa có khác biệt đáng kể** (nằm trong nhiễu giữa các lần train), không được kết luận cải thiện.
  - Mọi tuyên bố cải thiện cần `≥ 3` seeds trên cả baseline và nhánh cải tiến, kèm paired bootstrap 95% CI (`.agents/skills/rfdetr-arch-research/scripts/paired_bootstrap.py`) không chứa `0`.
