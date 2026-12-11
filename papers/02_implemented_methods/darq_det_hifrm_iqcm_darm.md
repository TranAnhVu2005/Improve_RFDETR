# DARQ-Det: DARM, HIFRM và IQCM

- **Nguồn PDF gốc**: [`EL_34_10_13.pdf`](../pdf/EL_34_10_13.pdf)
- **Tác giả**: Zihao Wang, Xiaolin Zhang\*, Ran Liu (University of Science and Technology Liaoning)
- **Tạp chí**: *Engineering Letters*, Vol. 34, Issue 10, Oct 2026, pp. 4374–4384 (Nhận 03/04/2026, Sửa 14/08/2026)
- **Nền tảng**: RF-DETR Medium (windowed DINOv2, $C_d=256$, FFN=2048, `33.36M` params, AdamW `lr=1e-4`, `lr_encoder=1.5e-4`, `wd=1e-4`, effective batch 16, 180 epochs, StepLR sau epoch 100).

---

## 1. Vị trí chèn & Công thức chính xác theo PDF

### 1.1 DARM — Degradation-Aware Restoration Module (Sec. III-B, Eqs. 1–3)
- **Vị trí**: Ngay ở đầu vào trước backbone (`I -> DARM -> I' -> Backbone`).
  $$R = \text{Conv}_3\big(\text{GELU}(\text{Conv}_2(\text{GELU}(\text{Conv}_1(I))))\big), \quad I' = I + \alpha R \quad \text{(Eqs. 1–2)}$$
  $$L_{\text{TV}} = \sum_{i,j} \left(|R_{i+1,j} - R_{i,j}| + |R_{i,j+1} - R_{i,j}|\right) \quad \text{(Eq. 3, training-only)}$$
- *(Số kênh conv, giá trị $\alpha$, và $\lambda_{\text{TV}}$ **không nêu trong PDF**.)*

### 1.2 HIFRM — Hierarchical IoU-Focused Refinement Module (Sec. III-C, Eqs. 4–10)
- **Vị trí**: **Training-only loss** áp lên cặp matched ở **mọi tầng decoder** (giữ nguyên Hungarian matching cost $\alpha_{\text{cls}}=2, \alpha_{\text{L1}}=5, \alpha_{\text{GIoU}}=2$):
  $$\mathcal{L}_{\text{GIoU}}^{(k)} = 1 - \text{GIoU}(\hat{b}_k, b_k), \quad \tilde{\mathcal{L}}_{\text{GIoU}}^{(k)} = \left(\mathcal{L}_{\text{GIoU}}^{(k)}\right)^{\gamma} \quad (\gamma > 1) \quad \text{(Eqs. 6–7)}$$
  $$\mathcal{L}_{\text{reg}} = \beta_{\text{L1}} \sum_{k=1}^{N_{\text{gt}}} \|\hat{b}_k - b_k\|_1 + \beta_{\text{GIoU}} \sum_{k=1}^{N_{\text{gt}}} \tilde{\mathcal{L}}_{\text{GIoU}}^{(k)} \quad (\beta_{\text{L1}}=5,\; \beta_{\text{GIoU}}=2) \quad \text{(Eqs. 8–10)}$$
- *(Giá trị cụ thể của $\gamma$ **không nêu trong PDF**, chỉ nêu $\gamma > 1$.)*

### 1.3 IQCM — IoU Quality Calibration Module (Sec. III-D, Eqs. 11–18)
- **Vị trí**: Gắn head `Linear + Sigmoid` lên query features tầng decoder cuối $H = \{h_i\}_{i=1}^{N_q}$:
  $$\hat{q}_i = \sigma(W_q h_i + b_q), \quad s_i = \max_{c \in \{1,\dots,C\}} \sigma(z_{i,c}), \quad \mathcal{I}_{\text{top}} = \text{TopM}(\{s_i\}, M) \quad \text{(Eqs. 12–14)}$$
  $$q_i^* = \begin{cases} \max_{1 \le j \le N_t} \text{IoU}(\hat{b}_i, b_j), & N_t > 0 \\ 0, & N_t = 0 \end{cases} \quad \text{(Eq. 16)}$$
  $$\mathcal{L}_{\text{IQC}} = -\frac{1}{M}\sum_{i \in \mathcal{I}_{\text{top}}} \left[q_i^* \log(\hat{q}_i) + (1 - q_i^*)\log(1 - \hat{q}_i)\right], \quad \mathcal{L}_{\text{IQCM}} = \lambda_{\text{IQCM}} \mathcal{L}_{\text{IQC}} \quad \text{(Eqs. 17–18)}$$
- **Lưu ý quan trọng**: Giá trị $M$, $\lambda_{\text{IQCM}}$, và **công thức kết hợp $P_{\text{final}}$ từ $P_{\text{cls}}$ và $\hat{q}_i$ lúc inference đều KHÔNG nêu trong PDF**.

---

## 2. Kết quả & Dấu hiệu bất nhất trong PDF (Tables II–VII)

- **Main benchmarks**: DARQ-Det tăng từ RF-DETR baseline lên `68.13%` (+1.11, RSOD-Haze), `91.62%` (+1.16, HRSC2016-Haze), `60.75%` (+0.85, RTTS).
- **Ablation đơn lẻ rất nhỏ** (+0.11 đến +0.35 điểm mAP trên 1 seed):
  - RSOD-Haze (Table V): Baseline `67.02` → `+DARM` `67.21` → `+HIFRM` `67.18` → `+IQCM` `67.13` → `All` `68.13`.
- **Lỗi bất nhất nghiêm trọng về Params trong PDF (Tables V–VII)**: Baseline `33.36M`, nhưng HIFRM (loss thuần 0 tham số) lại ghi `+0.02M` (`33.38M`), IQCM (`Linear(256,1)` = 257 tham số) ghi `+0.05M` (`33.41M`), và tổ hợp cả 3 ghi `+1.08M` (`34.44M`) — không cộng tính được.

---

## 3. Đánh giá chuyển giao & Lý do HIFRM thất bại trên tập thực phẩm

1. **HIFRM ($\gamma > 1$) phản tác dụng ở vùng IoU cao**: Trên tập nguyên liệu nấu ăn, baseline đã đạt `mAP50 = 0.9863`, `mAP50-95 = 0.8815`, nghĩa là đa số box matched có $\text{IoU} \in [0.75, 0.95] \Rightarrow \mathcal{L}_{\text{GIoU}} = 1 - \text{GIoU} \in [0.05, 0.25] < 1$. Khi nâng lũy thừa $\gamma = 2 > 1$, giá trị loss và gradient bị **thu nhỏ mạnh** ($\gamma x^{\gamma-1} \to 0$), làm yếu lực tinh chỉnh box ở IoU cao! Thực tế `HIFRM-only` (`experiments/v1/hifrm_only`) tụt xuống **`0.8700`** (`-0.0115`).
2. **IQCM**: `IQCM-only` (`experiments/v1/iqcm_only`) đạt `0.8768` (`-0.0047`). Lưu ý RF-DETR mặc định đã dùng `ia_bce_loss=True` (IoU-aware classification).
3. **DARM**: Chỉ dành cho ảnh sương mù, **không áp dụng** cho ảnh thực phẩm sạch.
