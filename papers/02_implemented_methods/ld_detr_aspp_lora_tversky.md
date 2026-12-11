# LD-DETR: ASPP, LoRA và Weighted Tversky Loss

- **Nguồn PDF gốc**: [`remotesensing-18-03486.pdf`](../pdf/remotesensing-18-03486.pdf)
- **Tác giả**: Qing Liu, Tingting Wu\*, Ling Han\* (AUST / Huainan Normal Univ. / Chang'an Univ.)
- **Tạp chí / DOI**: *Remote Sensing* 2026, 18, 3486 | DOI: [`10.3390/rs18203486`](https://doi.org/10.3390/rs18203486)
- **Nền tảng**: **RF-DETR Instance Segmentation** (DINOv2 ViT, `33.83M` params, PyTorch 2.11.0, RTX 3090). *(Số epoch, optimizer, LR, batch size và input resolution **không nêu trong PDF**.)*

---

## 1. Vị trí chèn & Công thức chính xác theo PDF

1. **Orientation-Aware Augmentation**: Xoay $0^\circ, 90^\circ, 180^\circ, 270^\circ$ + vertical flip (phù hợp ảnh viễn thám nhìn từ trên xuống).
2. **LoRA (Eq. 1)**: Chèn vào 5 lớp tuyến tính (`Q, K, V, FC1, FC2`) trong cả 12 block DINOv2 (60 lớp, rank $r=16$): $h = W_0 x + B A x$. Giảm tham số train từ `33.83M` xuống `15.31M` (41.07%).
3. **ASPP (Eq. 2)**: Chèn **ngay trước segmentation head** (trong nhánh segmentation), gồm 5 nhánh: `1×1 Conv`, 3 nhánh `3×3 Atrous Conv` với dilation `r ∈ {6, 12, 18}`, và `GAP + 1×1 + Upsample`.
4. **Weighted Tversky Loss (Eqs. 3–6)** — **Áp dụng cho nhánh Segmentation Mask**, thay Dice loss:
   $$TI(P, G, \alpha, \beta) = \frac{|P \cap G|}{|P \cap G| + \alpha |P \setminus G| + \beta |G \setminus P| + \varepsilon}, \quad L_{\text{Tversky}} = 1 - TI \quad \text{(Eqs. 3–4)}$$
   $$L_{\text{seg}} = \lambda_{\text{bce}} L_{\text{BCE}}(P, G) + \lambda_{\text{tversky}} L_{\text{tversky}}(P, G, \alpha, \beta) \quad \text{(Eq. 6)}$$
   - Mặc định: $\alpha=0.3, \beta=0.7, \lambda_{\text{tversky}}=2.0$ ($\lambda_{\text{bce}}$ **không nêu trong PDF**).

---

## 2. Kết quả chính trong PDF (Tables 4, 5, 8)

- **BLLD Test (3.003 ảnh sạt lở đất, Table 4 & 5)**:
  - RF-DETR Baseline: Det `63.43% mAP50:95` | Seg `59.10%`
  - `+ LoRA`: Det `64.38%` | Seg `59.02%`
  - `+ ASPP` (Table 5 & 8, dilation `6, 12, 18`): Det `63.82%` (`+0.39`) | Seg `57.89%` (**giảm** `-1.21`); các dilation khác `(2,4,8)` hay `(8,16,24)` làm tụt nặng cả Det lẫn Seg (`60.06%` / `59.66%`).
  - **LD-DETR (Full)**: Det `66.81%` | Seg `59.28%`.

---

## 3. Đánh giá chuyển giao sang RF-DETR-M (640×640, Object Detection)

1. **Weighted Tversky**: Được chứng minh **chỉ dành cho segmentation mask** (Eqs. 3–6), không áp dụng trực tiếp cho query classification logits trong object detection (đã khóa fail-fast trong repo).
2. **ASPP**: Vốn đặt ở nhánh segmentation và trong repo đã được adaptation sang detection ở nhánh `v2`, nhưng mọi tổ hợp có ASPP đều không vượt baseline `0.8815` (tốt nhất là `v2/aspp_egm_mfa` `0.8787` với `70.01 GFLOPs`).
3. **LoRA & Xoay 90°**: Không cần thiết khi fine-tune toàn bộ DINOv2 trên A100 và ảnh món ăn có hướng trọng lực tự nhiên (không xoay 90°/lật ngược).
