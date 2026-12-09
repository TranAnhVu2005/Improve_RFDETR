# Experiment Log (`TSV2026-122`)

Tổng hợp toàn bộ kết quả thực nghiệm trên tập **Test (1.481 ảnh, 32 lớp, 640×640)** dưới protocol chuẩn `common-coco-v7-640-b1`.

---

## 1. Baseline 8 mô hình (Từ `BaoCaoNCKH.docx`, Bảng 13)

| STT | Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50–95 | GFLOPs | Params | Latency | FPS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **RF-DETR-Medium (Baseline)** | **0.9794** | **0.9716** | **0.9755** | **0.9863** | **0.8815** | **39.09** | **33.60M** | **29.57 ms** | **33.81** |
| 2 | RT-DETR-L | 0.9770 | 0.9690 | 0.9730 | 0.9825 | 0.8746 | 109.32 | 32.87M | 38.85 ms | 25.70 |
| 3 | YOLO26x | 0.9727 | 0.9660 | 0.9693 | 0.9813 | 0.8733 | 104.46 | 58.88M | 21.04 ms | 47.54 |
| 4 | YOLOv11n | 0.9710 | 0.9604 | 0.9657 | 0.9818 | 0.8601 | 3.24 | 2.60M | 14.28 ms | 70.04 |
| 5 | FCOS (ResNet50-FPN) | 0.9593 | 0.9570 | 0.9581 | 0.9720 | 0.8238 | 81.20 | 32.19M | 24.28 ms | 41.18 |
| 6 | Faster R-CNN (ResNet50) | 0.9430 | 0.9560 | 0.9495 | 0.9658 | 0.8038 | 226.17 | 43.42M | 38.91 ms | 25.70 |
| 7 | RetinaNet | 0.9094 | 0.9568 | 0.9325 | 0.9624 | 0.7961 | 86.99 | 32.86M | 21.85 ms | 45.76 |
| 8 | Faster R-CNN (MobileNetV3) | 0.9465 | 0.9637 | 0.9550 | 0.9714 | 0.7955 | 3.27 | 19.11M | 20.33 ms | 49.19 |

---

## 2. Kết quả 17 thực nghiệm cải tiến RF-DETR-Medium (`v1` & `v2`)

> **Lưu ý**: `AP_small = -1.0` ở toàn bộ 17 lần chạy (tập test không có đối tượng nhỏ `< 32×32 px`). Tất cả số liệu bên dưới trích từ `result_RFDETR_Medium.json` trong `experiments/`.

| Hạng | Thư mục kết quả | Nhánh | mAP@50–95 | Δ vs Baseline | mAP@50 | mAP@75 | AP_m | AP_l | F1 | GFLOPs | Params (M) | FPS |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | **RF-DETR-Medium Baseline** | Base | **0.8815** | **0.0000** | **0.9863** | — | — | — | **0.9755** | **39.09** | **33.60** | **33.81** |
| 1 | [`experiments/v1/scu_only`](../experiments/v1/scu_only) | v1 | 0.8791 | -0.0024 | 0.9871 | 0.9556 | 0.7817 | 0.8857 | 0.9727 | 39.09 | 33.60 | 49.23 |
| 2 | [`experiments/v2/aspp_egm_mfa`](../experiments/v2/aspp_egm_mfa) | v2 | 0.8787 | -0.0028 | 0.9865 | 0.9542 | 0.7229 | 0.8860 | 0.9727 | 70.01 | 53.06 | 39.93 |
| 3 | [`experiments/v1/dqcd_only`](../experiments/v1/dqcd_only) | v1 | 0.8784 | -0.0031 | **0.9873** | **0.9557** | 0.7463 | **0.8864** | **0.9765** | 39.09 | 33.60 | 35.64 |
| 4 | [`experiments/v1/iqcm_only`](../experiments/v1/iqcm_only) | v1 | 0.8768 | -0.0047 | 0.9836 | 0.9551 | 0.7794 | 0.8833 | 0.9711 | 39.09 | 33.60 | 33.41 |
| 5 | [`experiments/v1/qar_only`](../experiments/v1/qar_only) | v1 | 0.8764 | -0.0051 | 0.9861 | 0.9533 | **0.7866** | 0.8826 | 0.9730 | 39.09 | 33.60 | 33.35 |
| 6 | [`experiments/v1/lue_only`](../experiments/v1/lue_only) | v1 | 0.8745 | -0.0070 | 0.9834 | 0.9528 | 0.7397 | 0.8813 | 0.9698 | 39.09 | 33.60 | 50.02 |
| 7 | [`experiments/v2/afpn_aspp_egm_mfa`](../experiments/v2/afpn_aspp_egm_mfa) | v2 | 0.8717 | -0.0098 | 0.9860 | 0.9535 | 0.7542 | 0.8807 | 0.9743 | 99.68 | 63.57 | 32.07 |
| 8 | [`experiments/v1/hifrm_only`](../experiments/v1/hifrm_only) | v1 | 0.8700 | -0.0115 | 0.9846 | 0.9519 | 0.7775 | 0.8765 | 0.9739 | 39.09 | 33.60 | 31.43 |
| 9 | [`experiments/v2/afpn_egm_mfa`](../experiments/v2/afpn_egm_mfa) | v2 | 0.8688 | -0.0127 | 0.9873 | 0.9525 | 0.7472 | 0.8788 | 0.9750 | 91.89 | 58.55 | 18.83 |
| 10 | [`experiments/v2/afpn_aspp`](../experiments/v2/afpn_aspp) | v2 | 0.8676 | -0.0139 | 0.9849 | 0.9503 | 0.7441 | 0.8770 | 0.9715 | 76.56 | 49.12 | 35.68 |
| 11 | [`experiments/v2/dqcd_afpn_aspp_mfa`](../experiments/v2/dqcd_afpn_aspp_mfa) | v2 | 0.8664 | -0.0151 | 0.9857 | 0.9531 | 0.7371 | 0.8773 | 0.9713 | 92.82 | 59.28 | 32.55 |
| 12 | [`experiments/v2/dqcd_afpn_mfa`](../experiments/v2/dqcd_afpn_mfa) | v2 | 0.8650 | -0.0165 | 0.9864 | 0.9480 | 0.7467 | 0.8745 | 0.9722 | 85.02 | 54.26 | 37.82 |
| 13 | [`experiments/v2/all5`](../experiments/v2/all5) | v2 | 0.8647 | -0.0168 | 0.9864 | 0.9454 | 0.7560 | 0.8756 | 0.9706 | 99.68 | 63.57 | 23.12 |
| 14 | [`experiments/v2/dqcd_afpn_aspp`](../experiments/v2/dqcd_afpn_aspp) | v2 | 0.8635 | -0.0180 | 0.9872 | 0.9479 | 0.7433 | 0.8748 | 0.9742 | 76.56 | 49.12 | 38.04 |
| 15 | [`experiments/v2/dqcd_afpn_egm`](../experiments/v2/dqcd_afpn_egm) | v2 | 0.8630 | -0.0185 | 0.9872 | 0.9481 | 0.7457 | 0.8743 | 0.9728 | 75.63 | 48.39 | 48.60 |
| 16 | [`experiments/v2/dqcd_afpn_aspp_egm`](../experiments/v2/dqcd_afpn_aspp_egm) | v2 | 0.8618 | -0.0197 | 0.9853 | 0.9454 | 0.7346 | 0.8730 | 0.9699 | 83.43 | 53.41 | 34.42 |
| 17 | [`experiments/v1/all6`](../experiments/v1/all6) | v1 | **0.7817** | **-0.0998** | 0.9873 | 0.9305 | 0.7516 | 0.7875 | 0.9725 | 39.18 | 33.69 | 31.34 |

---

## 3. Chẩn đoán & Bài học rút ra

1. **0/17 cấu hình vượt được Baseline (`0.8815`)**: Ghép cả 6 kỹ thuật v1 (`all6`) gây xung đột loss làm `mAP50-95` tụt xuống `0.7817`.
2. **AFPN và các khối neck nặng trên DINOv2 không hiệu quả**: Toàn bộ cấu hình có `AFPN` đều giảm `mAP50-95` (`0.8618–0.8717`) trong khi GFLOPs tăng tới `99.68` (+155%) và Params tăng lên `63.57M` (+89%).
3. **Điểm nghẽn thực sự là Localization ở IoU cao (`0.75–0.95`) và đối tượng cỡ vừa (`AP_medium`)**: `mAP50` đã bão hòa (~`0.986`), nhưng một số lớp có hình dạng biến thiên hoặc hay bị cắt hộp như `chicken` (`0.7208`), `okra` (`0.7536`), `chickenleg` (`0.7972`), `sweetpotato` (`0.8074`), `chickenwin` (`0.8236`), `onion` (`0.8296`) kéo `mAP50-95` xuống.
4. **Hướng đi tiếp theo**: Tập trung vào các kỹ thuật cải thiện trực tiếp chất lượng định vị hộp (`box regression / quality head / EIoU / zero-init residual`) thay vì ghép thêm các module trích xuất đặc trưng đa tỷ lệ nặng nề.
