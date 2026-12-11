# Bản đồ bài báo khoa học (`papers/INDEX.md`)

Toàn bộ **10 file PDF gốc** nằm trong [`papers/pdf/`](pdf/) và đã được đối chiếu 100% sang **10 bản tóm tắt kỹ thuật Markdown chuẩn xác** (100% các bài đều nghiên cứu trực tiếp trên **RF-DETR**, không có bài trùng lặp).

> **Nguyên tắc nghiên cứu**: Kết quả trên ảnh dưới nước, hầm mỏ, sương mù, vết nứt cầu hay y tế **không phải bằng chứng** sẽ tăng độ chính xác trên bộ 32 nguyên liệu nấu ăn (`mAP50=0.9863`, `mAP50-95=0.8815`, `AP_small=-1`). Mọi đề xuất mới phải bám sát điểm nghẽn thực tế: **định vị biên hộp chính xác ở ngưỡng IoU cao (`0.75–0.95`)** và **đối tượng cỡ vừa (`AP_medium`)**.

---

## 1. Bảng ánh xạ đầy đủ 10 PDF ↔ 10 Markdown

| STT | File PDF gốc (`papers/pdf/`) | Bản Markdown chuẩn hóa | Kỹ thuật cốt lõi | Trạng thái trong dự án |
|---:|---|---|---|---|
| 1 | [`2511.09554v2.pdf`](pdf/2511.09554v2.pdf) | [`01_core_detr/rf_detr_original_2025.md`](01_core_detr/rf_detr_original_2025.md) | RF-DETR (ICLR 2026): DINOv2, Projector P4, Group DETR, NAS | **Nền tảng (Baseline `0.8815`)** |
| 2 | [`fmars-13-1885615.pdf`](pdf/fmars-13-1885615.pdf) | [`02_implemented_methods/underwater_rfdetr_qar_mfa_uffr.md`](02_implemented_methods/underwater_rfdetr_qar_mfa_uffr.md) | UFFR, MFA, QAR | **Đã thử** (`QAR 0.8764`, `MFA` trong v2 — không vượt baseline; UFFR loại) |
| 3 | [`jimaging-12-00401-v2.pdf`](pdf/jimaging-12-00401-v2.pdf) | [`02_implemented_methods/spectral_detr_dqcd_scu_lue_dafd.md`](02_implemented_methods/spectral_detr_dqcd_scu_lue_dafd.md) | DAFD, DQCD (`τ=0.15` fallback), LUE, SCU | **Đã thử** (`SCU 0.8791`, `DQCD 0.8784`, `LUE 0.8745` — không vượt baseline) |
| 4 | [`EL_34_10_13.pdf`](pdf/EL_34_10_13.pdf) | [`02_implemented_methods/darq_det_hifrm_iqcm_darm.md`](02_implemented_methods/darq_det_hifrm_iqcm_darm.md) | DARM, HIFRM (`(1-GIoU)^γ`), IQCM | **Đã thử** (`IQCM 0.8768`, `HIFRM 0.8700` — γ>1 làm yếu gradient IoU cao) |
| 5 | [`s41598-026-68709-x_reference.pdf`](pdf/s41598-026-68709-x_reference.pdf) | [`02_implemented_methods/bridge_rfdetr_afpn_egm.md`](02_implemented_methods/bridge_rfdetr_afpn_egm.md) | AFPN, Edge Branch + EGM (Canny), Class-balanced sampling | **Đã thử** (toàn bộ run v2 có AFPN tụt `0.8618–0.8717` & phình GFLOPs) |
| 6 | [`remotesensing-18-03486.pdf`](pdf/remotesensing-18-03486.pdf) | [`02_implemented_methods/ld_detr_aspp_lora_tversky.md`](02_implemented_methods/ld_detr_aspp_lora_tversky.md) | ASPP, LoRA, Weighted Tversky (cho segmentation mask) | **Đã thử** (`ASPP` trong v2 không vượt baseline; Tversky không áp cho box) |
| 7 | [`electronics-15-02982 (1).pdf`](pdf/electronics-15-02982%20(1).pdf) | [`03_reference_or_rejected/lightweight_rfdetr_eiou_efficientformer.md`](03_reference_or_rejected/lightweight_rfdetr_eiou_efficientformer.md) | **EIoU Loss** (thay GIoU), EfficientFormerV2 | **Ưu tiên cao (Tier 1): EIoU** (`+1.3 AP50:95` trên DINOv2, 0 overhead); **Loại EfficientFormerV2** |
| 8 | [`2509.02599v1.pdf`](pdf/2509.02599v1.pdf) | [`03_reference_or_rejected/midog_rfdetr_hnm.md`](03_reference_or_rejected/midog_rfdetr_hnm.md) | Hard Negative Mining (crop vùng hoại tử SPIDER) | **Đã loại** (đặc thù dữ liệu mô bệnh học) |
| 9 | [`s41598-025-11725-0.pdf`](pdf/s41598-025-11725-0.pdf) | [`03_reference_or_rejected/rfo_hpo_rfdetr.md`](03_reference_or_rejected/rfo_hpo_rfdetr.md) | Red Fox Optimization (HPO) | **Đã loại** (trộn plot YOLO `dfl_loss`, 3 số mAP mâu thuẫn) |
| 10 | [`s41598-026-73522-7_reference (1).pdf`](pdf/s41598-026-73522-7_reference%20(1).pdf) | [`03_reference_or_rejected/mri_rfdetr_reference_caution.md`](03_reference_or_rejected/mri_rfdetr_reference_caution.md) | Multi-scale fusion & post-hoc heatmap | **Đã loại** (sai link dataset, mâu thuẫn kiến trúc & số liệu) |

---

## 2. Lộ trình ưu tiên đề xuất để vượt Baseline `0.8815`

Từ kết quả đối chiếu 10 PDF RF-DETR gốc và 17 thực nghiệm đã chạy (`docs/EXPERIMENT_LOG.md`):

1. **Tier 1 — Đánh thẳng vào Localization ở IoU cao (`0.75–0.95`), 0% chi phí inference**:
   - **EIoU Loss** (từ bài #7 [`lightweight_rfdetr_eiou_efficientformer.md`](03_reference_or_rejected/lightweight_rfdetr_eiou_efficientformer.md)): Tách phạt riêng `width` và `height` trên hộp bao nhỏ nhất; trên DINOv2 tăng `+1.3 AP50:95` với 0 tham số/FLOPs tăng thêm.
2. **Tier 2 — Tinh chỉnh đầu dự đoán & trọng số nhẹ (zero-init)**:
   - **Zero-init decoupled / localization-quality head & EMA weight soup** (theo hướng ghi nhận trong `.agents/skills/rfdetr-arch-research/references/experiment-log.md`), đảm bảo bước 0 tương đương hoàn toàn với pretrained baseline.
3. **Không lặp lại (Dead ends đã kiểm chứng)**:
   - **Không** chèn các khối neck đa tỷ lệ nặng (`AFPN`, `ASPP`, `MFA`) lên 4 tap cùng kích thước của DINOv2.
   - **Không** dùng `HIFRM` với $\gamma > 1$ (làm yếu gradient khi $1 - \text{GIoU} < 1$), `UFFR`, `DARM`, `EfficientFormerV2`, `Weighted Tversky`, `RFO`, `HNM`.
