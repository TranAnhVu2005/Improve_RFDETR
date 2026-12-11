# Project Context (`TSV2026-122` — RF-DETR-M Food Ingredient Detection)

> **Đọc file này đầu tiên.** Đây là bản tóm tắt toàn bộ sự thật đã xác nhận của dự án để bất kỳ AI agent nào có thể bắt tay vào việc ngay lập tức mà **không cần quét lại toàn bộ repo**. Chi tiết quy trình kỹ thuật nằm trong [`.agents/skills/rfdetr-arch-research/SKILL.md`](.agents/skills/rfdetr-arch-research/SKILL.md) và các rule bắt buộc nằm trong [`AGENTS.md`](AGENTS.md).

---

## 1. Mục tiêu đề tài & Mục tiêu kỹ thuật hiện tại

- **Đề tài NCKH (`TSV2026-122`, ĐH Cần Thơ)**: *Gợi ý công thức nấu ăn dựa trên hình ảnh cho các món ăn truyền thống khu vực Đồng bằng sông Cửu Long*.
- **Bài toán của repo này**: Phát hiện **32 loại nguyên liệu thực phẩm thô** (`1=beef` … `32=tomato`) từ ảnh chụp để làm đầu vào cho hệ thống gợi ý món ăn.
- **Mục tiêu cốt lõi hiện tại**: Thiết kế cải tiến cho **RF-DETR-Medium (`rfdetr==1.11.2`)** để **vượt qua Baseline `mAP50-95 = 0.8815`** một cách có ý nghĩa thống kê (paired bootstrap + multi-seed) và giữ được chi phí inference hợp lý.

---

## 2. Bản đồ thư mục dự án

| Thư mục / File | Vai trò |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Quy tắc bắt buộc, lệnh chuẩn và chuẩn báo cáo cho mọi AI agent. |
| [`docs/`](docs/) | Hồ sơ đề tài (`proposal/`), báo cáo tổng kết (`report/BaoCaoNCKH.docx`), [`PROJECT_PROTOCOL.md`](docs/PROJECT_PROTOCOL.md), [`EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md). |
| [`papers/`](papers/) | **10 PDF gốc (`pdf/`) ↔ 10 Markdown chuẩn hóa** (100% về RF-DETR), tra cứu qua [`papers/INDEX.md`](papers/INDEX.md). |
| [`configs/`](configs/) | 18 file YAML (`baseline.yaml`, `v1/*.yaml`, `v2/*.yaml`) điều khiển bật/tắt kỹ thuật bằng cờ boolean. |
| [`training/`](training/) | Code train trên Modal A100: [`modal_train.py`](training/modal_train.py), [`train_baseline.py`](training/train_baseline.py), [`train_improve_v1.py`](training/train_improve_v1.py), [`train_improve_v2.py`](training/train_improve_v2.py), [`epoch_logger.py`](training/epoch_logger.py). |
| [`evaluation/`](evaluation/) | Đánh giá COCO chính thức [`common_evaluate.py`](evaluation/common_evaluate.py), adapters khôi phục module (`rfdetr_custom_inference.py`, `rfdetr_v2_inference.py`), `models_config.json`, `profiles/v1|v2/*.json`. |
| [`experiments/`](experiments/) | Lưu trữ kết quả test đã hoàn tất cho 17 run (`v1/` 7 run, `v2/` 10 run). |
| [`scripts/`](scripts/) & [`tests/`](tests/) | [`download_dataset.py`](scripts/download_dataset.py) và [`test_improve_v1.py`](tests/test_improve_v1.py). |
| `artifacts/` | Chứa checkpoint nặng cục bộ (`.pth`, `.ckpt`), đã git-ignore. |
| [`.agents/skills/rfdetr-arch-research/`](.agents/skills/rfdetr-arch-research/SKILL.md) | Skill quy trình nghiên cứu + scripts `compare_results.py` và `paired_bootstrap.py`. |

---

## 3. Dataset & Protocol bất biến

- **Dataset**: Roboflow `nckhcict2025/completed-project/v5` (lưu trên Modal Volume `rfdetr-storage` tại `/vol/datasets/completed-project-5/coco`).
  - **32 lớp** (1-based: `1=beef` … `32=tomato`; bỏ qua junk class 0 annotation).
  - **Tổng 14.810 ảnh / 38.010 BBox**, chia cố định **70 / 20 / 10**:
    - **Train**: `10.353` ảnh (`26.317` BBox)
    - **Valid**: `2.976` ảnh (`7.782` BBox) — chọn `best.pth` và mọi cấu hình/threshold
    - **Test**: `1.481` ảnh (`3.911` BBox, annotation SHA-256 `d7f69d3b...`) — **chỉ chấm cuối cùng 1 lần**
  - **Đặc trưng phân bố**: `AP_small = -1.0` (**0 vật thể nhỏ `< 32×32 px`** trong tập test).
- **Stack & Siêu tham số cố định**:
  - `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `transformers>=5.1`
  - GPU: `NVIDIA A100` trên Modal (`rfdetr-storage` mount tại `/vol`)
  - Input `640×640`, `max_epochs=80`, `early_stopping patience=10`, `seed=42` (đa seed dùng thêm `7`, `123`), `batch_size=16`.
- **Evaluator chính thức**: [`evaluation/common_evaluate.py`](evaluation/common_evaluate.py) dưới protocol **`common-coco-v7-640-b1`** (`pycocotools.COCOeval`, `conf=0.0`, `max_det=100`, `batch=1`, operating point `conf=0.55 / IoU=0.50`).

---

## 4. Trạng thái Baseline & Toàn bộ 17 thực nghiệm đã chạy

- **Baseline RF-DETR-Medium** (dẫn đầu 8 mô hình trong `BaoCaoNCKH.docx`):
  - `Precision = 0.9794`, `Recall = 0.9716`, `F1 = 0.9755`, **`mAP@50 = 0.9863`**, **`mAP@50-95 = 0.8815`**, `39.09 GFLOPs`, `33.60M Params`, `29.57 ms` (`33.81 FPS`).
- **Kết quả 17 run cải tiến (`v1` & `v2`)**: **0 / 17 vượt được `0.8815`**:
  - **Top 3**: `experiments/v1/scu_only` (`0.8791`), `experiments/v2/aspp_egm_mfa` (`0.8787`), `experiments/v1/dqcd_only` (`0.8784` — `mAP50=0.9873`, `F1=0.9765`).
  - `experiments/v1/all6` xung đột loss tụt xuống **`0.7817`** (`-0.0998`).
  - Toàn bộ 9 run nhánh `v2` chứa **`AFPN`** đều giảm `mAP50-95` (`0.8618–0.8717`) và làm phình chi phí lên tới `99.68 GFLOPs` (+155%) / `63.57M Params` (+89%).

---

## 5. Chẩn đoán điểm nghẽn & Hướng đi tiếp theo

1. **Điểm nghẽn thực sự**: `mAP@50 = 0.9863` đã gần bão hòa (mô hình không bị miss object). Khoảng hụt nằm ở **Localization ở ngưỡng IoU cao (`0.75–0.95`)** và **`AP_medium`** (`~0.75–0.78`), tập trung ở các lớp: `chicken` (`0.7208`), `okra` (`0.7536`), `chickenleg` (`0.7972`), `sweetpotato` (`0.8074`), `chickenwin` (`0.8236`), `onion` (`0.8296`).
2. **Dead ends đã chứng minh — KHÔNG lặp lại**:
   - Không gắn các khối CNN neck đa tỷ lệ nặng (`AFPN`, `ASPP`, `MFA`) lên 4 tap cùng kích thước của DINOv2-S (`40×40` P4).
   - Không dùng `HIFRM` với $\gamma > 1$ (khi $1 - \text{GIoU} < 1$, lũy thừa $\gamma > 1$ làm yếu gradient tinh chỉnh ở IoU cao).
   - Không dùng `UFFR`, `DARM`, `EfficientFormerV2`, `Weighted Tversky`, `RFO`, `MIDOG HNM`, bài `MRI`.
3. **Hướng ưu tiên cho giai đoạn tới**:
   - **Tier 1 (0% chi phí inference)**: **EIoU Loss** ([`lightweight_rfdetr_eiou_efficientformer.md`](papers/03_reference_or_rejected/lightweight_rfdetr_eiou_efficientformer.md)) thay GIoU để phạt trực tiếp sai số `width/height` ở IoU cao.
   - **Tier 2 (Chi phí rất nhẹ, zero-init)**: Decoupled / localization-quality head + EMA weight soup (theo kinh nghiệm ghi trong [`.agents/skills/rfdetr-arch-research/references/experiment-log.md`](.agents/skills/rfdetr-arch-research/references/experiment-log.md)).
