# Chiến lược & Bản đồ Kỹ thuật Cải tiến `RF-DETR-Medium` (`TSV2026-122`)

Tài liệu này tổng hợp toàn bộ các kỹ thuật có thể áp dụng cho `RF-DETR-Medium` (`DINOv2 → Projector P4 40×40 → 4-layer Decoder → bbox/class head → PostProcess`), được **sắp xếp theo độ ưu tiên từ cao xuống thấp** dựa trên dữ liệu thực nghiệm đã kiểm chứng dưới protocol chuẩn `common-coco-v7-640-b1` (`rfdetr==1.11.2`).

---

## 1. Mốc đối chiếu & Chẩn đoán điểm nghẽn hiện tại

- **Baseline chuẩn trên `rfdetr==1.11.2`** ([`experiments/v3/baseline_1_11_2/result_RFDETR_Medium.json`](../experiments/v3/baseline_1_11_2/result_RFDETR_Medium.json)):
  - `mAP@50-95 = 0.8783`, `mAP@50 = 0.9866`, `mAP@75 = 0.9561`, `AP_medium = 0.7745`, `AP_large = 0.8861`
  - `Precision = 0.9801`, `Recall = 0.9716`, `F1 = 0.9759`
  - `GFLOPs = 39.09`, `Parameters = 33.60M`, `Latency = 20.66 ms`, `FPS = 48.40`
  - *(Lưu ý: Baseline cũ `0.8815` trong `BaoCaoNCKH.docx` được train trước khi `rfdetr==1.11.2` đổi backend augmentation mặc định từ Albumentations sang `torchvision`, gây dịch chuyển `-0.0032`)*
- **Điểm nghẽn thực tế của tập 32 nguyên liệu (1.481 ảnh Test, `AP_small = -1`)**:
  1. `mAP@50 = 0.9866` đã bão hòa → mô hình **không thiếu khả năng nhận diện**.
  2. Mất điểm tập trung hoàn toàn ở **độ khít biên hộp tại IoU cao (`0.75–0.95`)** và **vật thể cỡ vừa (`AP_medium = 0.7745`)**, đặc biệt trên các lớp hình dạng biến thiên / gán nhãn thủ công như `chicken (0.7288)`, `okra (0.7345)`, `chickenleg (0.7993)`, `corn (0.8119)`, `onion (0.8207)`.
  3. Phân tích lỗi dự đoán cho thấy phần lớn FP ở ngưỡng `0.55` là **hộp cắt lệch một phần vật thể** nhưng có confidence cao, còn phần lớn FN là **hộp đã định vị đúng (`IoU >= 0.50`) nhưng bị chấm confidence `< 0.55`**.

---

## 2. Danh mục kỹ thuật cải tiến theo độ ưu tiên (Cao → Thấp)

### Tier 1 — Ưu tiên CAO NHẤT *(Đánh thẳng vào IoU 0.75–0.95, ranking & nhiễu chọn epoch)*

| Ưu tiên | Kỹ thuật | Vị trí gắn trong RF-DETR-M | Giải quyết vấn đề gì? | Chi phí Inference |
|---:|---|---|---|---|
| **#1** | **D-FINE FDR / FGL** *(Fine-Grained Distribution Refinement)* | Decoder `bbox_embed` (zero-init) | Thay vì hồi quy 4 số `(cx, cy, w, h)` trực tiếp, học phân phối xác suất tinh cho 4 cạnh hộp → tăng độ sắc nét biên hộp ở `IoU 0.80–0.95` và `AP_medium`. | Rất nhẹ (`~+0.35M params`, `+0.15 GFLOPs`) |
| **#2** | **GFLv2 DGQP + QAR Score Fusion** *(Quality-Aware Ranking)* | Decoder + `PostProcess` (`β` chọn trên Val) | Dùng độ sắc nét của phân phối 4 cạnh để dự đoán chất lượng IoU và trộn điểm `score = cls^(1-β) · q^β` → đẩy hộp khít lên trên, hạ hộp cắt lệch, cứu hộp đúng bị chấm điểm thấp. | Cực nhẹ (`~+0.15M params`, `+0.06 GFLOPs`) |
| **#3** | **EMA Greedy Weight Soup** *(chọn 100% trên tập Val)* | Training / Checkpoint selection | Trung bình trọng số top-k EMA checkpoints trên vùng val plateau → triệt nhiễu chọn epoch, làm mượt tọa độ hộp trên dữ liệu gán nhãn thủ công. | **0% (`+0 Params`, `+0 ms`)** |
| **#4** | **Khôi phục Albumentations `AUG_CONFIG` + Multi-scale Training** | Data / Training recipe | Khôi phục `-0.0032` drift từ `torchvision` backend ở `rfdetr==1.11.2`, kết hợp dải scale hợp lý cho cả ảnh chụp xa và chụp gần (phải áp dụng đồng bộ cho cả Baseline lẫn nhánh mới). | **0%** |

---

### Tier 2 — Ưu tiên TRUNG BÌNH–CAO *(0% chi phí inference hoặc rất nhẹ, đáng thử nếu cài chuẩn)*

| Ưu tiên | Kỹ thuật | Vị trí gắn trong RF-DETR-M | Giải quyết vấn đề gì? | Chi phí Inference |
|---:|---|---|---|---|
| **#5** | **Wise-IoU (WIoU)** hoặc **EIoU/CIoU đồng bộ cả Hungarian Matcher & Loss** | `HungarianMatcher` + `SetCriterion.loss_boxes` | Sửa lỗi lệch mục tiêu của nhánh `v3` (chỉ đổi loss mà giữ matcher dùng GIoU). Riêng **WIoU** giảm phạt động cho hộp gán nhãn thủ công hơi lệch. | **0%** |
| **#6** | **IoU-Aware Classification / Varifocal Loss (VFL) nâng cường** | `SetCriterion.loss_labels` | Dùng IoU thật làm soft target mạnh hơn cho nhánh phân loại → đồng bộ confidence với độ khít hộp mà không cần thêm nhánh phụ. | **0%** |
| **#7** | **Decoupled Detection Head** *(tách nhánh Cls & Reg)* | Decoder head (zero-init residual) | Tách biểu diễn phân loại và định vị để 2 tác vụ không kéo nhau khi tối ưu IoU cao. | Nhẹ (`~+0.3–0.5M params`) |
| **#8** | **SCU / DQCD** *(Contrastive Denoising & Calibration)* | Training-only loss (`SetCriterion`) | Hai kỹ thuật duy nhất ở `v1` giữ mức ngang/nhỉnh hơn nhẹ Baseline `0.8783` (`SCU 0.8791`, `DQCD 0.8784`); hỗ trợ tách các cặp lớp dễ nhầm lẫn. | **0%** |

---

### Tier 3 — Ưu tiên THẤP *(Hiệu quả hạn chế trên DINOv2 1 mức `40×40`)*

| Ưu tiên | Kỹ thuật | Nhận xét thực tế |
|---:|---|---|
| **#9** | **Post-Projector Lightweight ASPP** (`d=(3,6,12)` hoặc `(6,12,18)`) | DINOv2 đã có global self-attention; trên `1.11.2`, `aspp_d6_12_18` đạt `0.8769` (`-0.0014` so với `0.8783`). Chỉ cân nhắc nếu muốn kiểm tra thêm `d=(3,6,12)` cho `AP_medium`. |
| **#10** | **EGM (Edge-Guided Module / Canny Edge Loss)** | Dễ bị nhiễu bởi nền bếp/chợ phức tạp; hiệu quả nhỏ so với chi phí. |
| **#11** | **Class-Balanced Sampling / Loss Reweighting** | Có thể kéo nhẹ lớp yếu (`chicken`, `okra`, `sweetpotato`) nhưng dễ ảnh hưởng nhẹ tới lớp mạnh. |
| **#12** | **QAR đơn lẻ (chỉ học vector scale query)** | Không gắn trực tiếp với chất lượng định vị nên hiệu quả yếu (`v1/qar_only = 0.8764`). |

---

### Tier 4 — KHÔNG NÊN DÙNG *(Đã có bằng chứng thất bại hoặc sai kiến trúc)*

- **AFPN & các khối neck multi-scale nặng (`MFA` kernel 5/7/9 trên 4 tap DINOv2 cùng lưới):** Tăng vọt lên `70–99 GFLOPs` / `50–63M params`, toàn bộ run đều giảm mạnh (`0.8618–0.8717`).
- **HIFRM với $\gamma > 1$ (`(1 - GIoU)^γ`):** Làm suy giảm gradient đúng lúc hộp sắp khít (`1 - GIoU < 1`), tụt xuống `0.8700`.
- **Ghép nhiều loss cùng lúc (`all6`):** Xung đột gradient, sập xuống `0.7817`.
- **Các kỹ thuật lệch miền / sai bài toán:** `UFFR` (ảnh dưới nước), `Weighted Tversky` (segmentation mask), `EfficientFormerV2` (thay DINOv2), `HNM` (mô bệnh học), `RFO`.

---

## 3. Hai chiến lược triển khai đề xuất

### Chiến lược A — Tối đa hóa độ chính xác & Đẹp cho bài báo Ablation *(Khuyên dùng)*
Tập trung vào **Tier 1 (#1 + #2 + #3)**: **`FDR + DGQP/QAR + EMA Soup`**.

Bảng Ablation 5 dòng chuẩn mực (`M0 → M4`):

| Mã | Biến thể | `FDR` | `DGQP + QAR` | `EMA Soup` | Mục đích chứng minh trong bài báo |
|---|---|---:|---:|---:|---|
| **M0** | **Baseline (`1.11.2`)** | ✗ | ✗ | ✗ | Mốc đối chiếu chuẩn (`0.8783`) |
| **M1** | **Baseline + EMA Soup (`native`)** | ✗ | ✗ | ✓ | Tách riêng đóng góp của Weight Soup (`0` chi phí inference) |
| **M2** | **+ FDR only** | ✓ | ✗ | ✗ | Đóng góp thuần của tinh chỉnh phân phối biên hộp (`mAP@75`, `AP_medium`) |
| **M3** | **+ FDR + DGQP/QAR (Single EMA)** | ✓ | ✓ | ✗ | Đóng góp thuần của **kiến trúc** (chưa có Weight Soup) |
| **M4** | **Full (`FDR + DGQP/QAR + Soup`)** | ✓ | ✓ | ✓ | Phiên bản đề xuất hoàn chỉnh (`~+0.50M params`) |

**Mẹo tiết kiệm 50% GPU:** Lưu top-5 EMA checkpoints (chọn trên Val) trong mỗi lần train để **1 lần train Baseline** xuất ra cả `M0` và `M1`, **1 lần train Full** xuất ra cả `M3` và `M4` (chỉ cần 3 lần train cho toàn bộ 5 dòng trên 1 seed).

### Chiến lược B — Giữ nguyên 100% tốc độ & kích thước mô hình (`0` tham số thêm)
Tập trung vào **Tier 1 (#3 + #4) + Tier 2 (#5/#6)**: **`EMA Soup + WIoU/EIoU đồng bộ Matcher + Albumentations/Multi-scale`**. Giữ nguyên `33.60M Params / 39.09 GFLOPs / ~48 FPS`.

---

## 4. Quy tắc kiểm chứng bắt buộc trước khi kết luận bài báo

1. **Chấm điểm duy nhất bằng `evaluation/common_evaluate.py`** (`common-coco-v7-640-b1`).
2. **Không dùng tập Test** để chọn best epoch, weight soup hay hệ số `β` của QAR (mọi bước chọn phải thực hiện trên tập **Val**).
3. **Đủ bằng chứng thống kê**: Sau khi chốt biến thể thắng trên seed `42`, chạy thêm tối thiểu 2 seeds (`7`, `123`) cho cả Baseline và Full (`≥ 3 seeds/nhánh`) rồi chạy `paired_bootstrap.py --n-boot 2000` (95% CI không chứa `0`).
