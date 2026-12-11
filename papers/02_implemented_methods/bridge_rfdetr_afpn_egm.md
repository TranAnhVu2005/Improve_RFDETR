# Bridge-RF-DETR: AFPN, Edge Branch và EGM

- **Nguồn PDF gốc**: [`s41598-026-68709-x_reference.pdf`](../pdf/s41598-026-68709-x_reference.pdf)
- **Tác giả**: Zhen Yu, Siyang Li, Wei Gao\*, Zhen Liu\* (CUHK / China)
- **Tạp chí / DOI**: *Scientific Reports* (2026, Article in Press) | DOI: [`10.1038/s41598-026-68709-x`](https://doi.org/10.1038/s41598-026-68709-x)
- **Nền tảng**: RF-DETR (`43.8M` params, `178.4 GFLOPs` @ `640×640`, AdamW `lr=1e-4`, `wd=1e-4`, cosine LR, `batch_size=16`, 200 epochs, 3 random seeds).

---

## 1. Kiến trúc & Công thức chính xác theo PDF

1. **AFPN (Asymptotic Feature Pyramid Network)**: Chèn giữa DINOv2 backbone và RF-DETR Projector; lấy 4 feature maps ($C_2, C_3, C_4, C_5$), trộn tiệm cận 3 giai đoạn bằng Adaptive Spatial Fusion (ASF) và chọn mức $P_3$ đưa tiếp xuống.
2. **Edge Branch (EB)**: Nhánh phụ song song nối từ $F_2, F_3, F_4$ dự đoán bản đồ biên $\hat{E}$, giám sát bằng **pseudo-edge** $E$ tạo từ ảnh xám → Gaussian $3\times3$ → Canny $(50, 150)$ → **chỉ giữ biên nằm trong GT bounding box** (ngoài box đặt 0), dùng BCE loss $L_{\text{edge}}$ với $\lambda_{\text{edge}} = 0.10$.
3. **EGM (Edge Guidance Module)**: Chèn 1 khối EGM giữa $P_3$ (AFPN) và Projector: ghép kênh $P_3$ với đặc trưng biên $E_g$ → depthwise separable conv $3\times3$ + pointwise $1\times1$ → cộng residual với $P_3$.
4. **Class-Balanced Sampling & Tổng Loss (Eqs. 1–4)**:
   $$w_c = \frac{1}{\log(1 + n_c)} \quad \text{(Eq. 1)}, \quad L_{\text{cls}} = -\alpha_t (1 - p_t)^\gamma \log(p_t) \quad \text{(Eq. 2)}$$
   $$L_{\text{reg}} = \lambda_1 L_{L_1} + \lambda_2 L_{\text{GIoU}} \quad \text{(Eq. 3)}, \quad L_{\text{total}} = L_{\text{cls}} + L_{\text{reg}} + \lambda_{\text{edge}} L_{\text{edge}} \quad (\lambda_{\text{edge}}=0.10) \quad \text{(Eq. 4)}$$

---

## 2. Kết quả chính & Ablation (Tables 2, 4, 5, 6)

- **3-Seed Stability trên Bridge Damage (3.132 ảnh, Table 5)**: RF-DETR `0.846 ± 0.003` mAP@0.5 → Bridge-RF-DETR **`0.862 ± 0.003`** (`+0.016`, latency `28.87 → 31.29 ms`, Params `43.8M → 47.1M`, GFLOPs `178.4 → 196.7`).
- **Component Ablation (Table 4 — lưu ý: PDF chỉ báo cáo `mAP@0.5` và COCO `AP_small/medium/large`, không báo cáo `mAP50-95` tổng)**:
  - Baseline: `0.846` mAP50 (`AP_M=0.585`, `AP_L=0.675`)
  - `+ AFPN`: `0.853` (`AP_M=0.621`, `AP_L=0.692`)
  - `+ AFPN + EB + EGM`: `0.860` (`AP_M=0.644`, `AP_L=0.718`)
  - `+ Long-tail sampling`: `0.862` (`AP_M=0.656`, `AP_L=0.723`)

---

## 3. Đánh giá chuyển giao & Kết quả thực tế trong repo

- **AFPN đã chứng minh không phù hợp với RF-DETR-M (`v2`)**: 4 tap của DINOv2 trong RF-DETR-M có **cùng lưới không gian** (không phải kim tự tháp đa tỷ lệ $C_2$–$C_5$). Khi ép AFPN vào `v2`, toàn bộ 9 run có AFPN đều giảm `mAP50-95` (`0.8618–0.8717` so với baseline `0.8815`) và làm phình GFLOPs lên tới `99.68` (+155%).
- **EGM**: Canny $(50, 150)$ trên vết nứt bê tông rất sạch, nhưng trên nguyên liệu thực phẩm có nhiều vân/kết cấu bề mặt (rau, thịt), Canny bên trong GT box dễ sinh nhiễu nội bộ hơn là đường bao vật thể.
