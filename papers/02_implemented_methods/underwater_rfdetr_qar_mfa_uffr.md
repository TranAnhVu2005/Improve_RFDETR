# Improved Transformer-Based Detection of Underwater Plastic Debris (UFFR, MFA, QAR)

- **Nguồn PDF gốc**: [`fmars-13-1885615.pdf`](../pdf/fmars-13-1885615.pdf)
- **Tác giả**: Yiyang Li, Mengsong Luan, Hanpeng Yu, Huayun Yu\* (Yangtze University)
- **Tạp chí / DOI**: *Frontiers in Marine Science* 13:1885615 (24/07/2026) | DOI: [`10.3389/fmars.2026.1885615`](https://doi.org/10.3389/fmars.2026.1885615)
- **Nền tảng**: RF-DETR (`dinov2_windowed_small`, 2 decoder layers, `num_queries=300`, `group_detr=13`, PyTorch 2.5.1). Tên variant cụ thể (Base/Medium) **không nêu trong PDF**.

---

## 1. Vị trí chèn & Công thức chính xác theo PDF

### 1.1 UFFR — Underwater Frequency-Aware Feature Reweighting (Sec. 3.2, Eqs. 1–7)
- **Vị trí**: Sau backbone DINOv2, trước neck (chỉ số stage/tap cụ thể **không nêu trong PDF**). Tính ở `fp32`:
  $$\hat{\mathbf{F}} = \mathcal{F}_{\text{ortho}}(\mathbf{F}), \quad \tilde{\mathbf{F}} = \mathcal{S}(\hat{\mathbf{F}}) \quad \text{(Eqs. 2–3)}$$
  $$u_h = -1 + \frac{2(h-1)}{H-1}, \quad v_w = -1 + \frac{2(w-1)}{W-1}, \quad r(h,w) = \sqrt{u_h^2 + v_w^2} \quad \text{(Eq. 4)}$$
  $$\text{low\_mask}(h,w) = \mathbb{I}(r(h,w) < r_0), \quad \text{high\_mask} = 1 - \text{low\_mask} \quad (r_0 = 0.6) \quad \text{(Eq. 5)}$$
  $$\mathbf{M}(h,w) = \alpha_{\text{low}}\,\text{low\_mask}(h,w) + \alpha_{\text{high}}\,\text{high\_mask}(h,w) \quad \text{(Eq. 6)}$$
  $$\mathbf{F}_r = \operatorname{Re}\!\left(\mathcal{F}_{\text{ortho}}^{-1}\!\left(\mathcal{S}^{-1}(\tilde{\mathbf{F}} \odot \mathbf{M})\right)\right) \quad \text{(Eq. 7)}$$
- **Mặc định**: `freq_radius=0.6`, `alpha_low_init=0.95`, `alpha_high_init=1.55`.

### 1.2 MFA — Multi-Scale Frequency-Aware Attention (Sec. 3.3, Eqs. 8–15)
- **Vị trí**: Giữa output của neck và encoder. Là bộ lọc tần số **trong miền không gian** (không dùng FFT):
  $$\mathbf{X}_{\text{ms}} = \frac{1}{K}\sum_{k=1}^{K}\mathbf{F}^{(k)} \quad (K=3,\text{ kernels } 5\times5, 7\times7, 9\times9) \quad \text{(Eq. 9)}$$
  $$\mathbf{X}_{\text{low}} = \operatorname{AvgPool}_{3\times 3}(\mathbf{X}_{\text{ms}}), \quad \mathbf{X}_{\text{high}} = \mathbf{X}_{\text{ms}} - \mathbf{X}_{\text{low}} \quad \text{(Eqs. 10–11)}$$
  $$\mathbf{X}_{\text{freq}} = \mathbf{X}_{\text{low}} + \alpha_{\text{mfa}}\,\mathbf{X}_{\text{high}} \quad (\alpha_{\text{mfa}}=0.75) \quad \text{(Eq. 12)}$$
  $$\mathbf{G} = \sigma(\text{Conv}_{1\times 1}(\mathbf{X}_{\text{freq}})), \quad \mathbf{X}_{\text{gate}} = \mathbf{X}_{\text{freq}} \odot \mathbf{G} \quad \text{(Eqs. 13–14)}$$
  $$\mathbf{X}_{\text{out}} = \mathbf{X} + \gamma \cdot \operatorname{Dropout}_{2d}(\mathbf{X}_{\text{gate}}) \quad \text{(Eq. 15, theo sau bởi nan\_to\_num)}$$
- **Mặc định**: `mfascales=(1, 2, 3)`, `mfa_freq_alpha=0.75`, `mfa_dropout=0.15`, `init_scale=1e-3` ($\gamma$). *(Chi tiết conv thường hay depthwise, norm/activation bên trong nhánh **không nêu trong PDF**.)*

### 1.3 QAR — Query Adaptive Reweighting (Sec. 3.4, Eqs. 16–19)
- **Vị trí**: Trước decoder attention trên tensor query $\mathbf{Q} \in \mathbb{R}^{B \times N \times d}$ (Sec. 3.4; Fig. 1 vẽ sau Encoder). Đây là **prior tĩnh học theo chỉ số query**, không phụ thuộc ảnh đầu vào:
  $$s_i = s_{\min} + (s_{\max} - s_{\min})\,\sigma(\ell_i), \quad i = 1, \dots, N_q \quad \text{(Eq. 17)}$$
  - Khi inference ($N = N_q$): $Q'_{b,i,j} = s_i Q_{b,i,j}$ (Eq. 18).
  - Khi train với `group_detr` ($N = N_q G$): reshape thành $(B, G, N_q, d)$, nhân $s_i$ theo trục $N_q$, reshape lại (Eq. 19).
- **Mặc định**: `s_init=1.0`, `s_min=0.5`, `s_max=2.0`, `group_detr=13`.

---

## 2. Siêu tham số & Kết quả chính (Sections 4.3–4.4, Tables 2–4)

- **Train (Sec. 4.3)**: Seed `42`, `384×384`, `batch_size=8`, `max_epochs=50`, AdamW (`lr=8.02e-5`, `wd=1.63e-5`, `dropout=0.25`, `grad_clip=0.19` — tìm bằng Optuna 50 trials trên TrashCan cho mô hình cải tiến). Patience cụ thể **không nêu trong PDF**.
- **TrashCan Ablation (Table 2, 7.212 ảnh, 22 lớp)**:

| Nhóm | UFFR | MFA | QAR | P (%) | R (%) | F1 (%) | mAP50 (%) | mAP50:95 (%) | FPS |
|---|:-:|:-:|:-:|---:|---:|---:|---:|---:|---:|
| G1 (Baseline) | — | — | — | 83.59 | 70.00 | 76.20 | 82.98 | 60.53 | **51.25** |
| G2 | ✓ | — | — | 84.85 | 77.00 | 80.74 | 88.05 | 66.24 | 50.03 |
| G3 | — | ✓ | — | 88.28 | 76.00 | 81.68 | 88.58 | 67.26 | 43.76 |
| G4 | — | — | ✓ | 83.71 | 81.00 | 82.33 | 88.68 | 66.91 | 41.29 |
| **G5** | — | ✓ | ✓ | 89.59 | 81.00 | 85.08 | 90.08 | **70.39** | 45.19 |
| G6 | ✓ | ✓ | — | 83.04 | **85.00** | 84.01 | 89.64 | 69.29 | 42.33 |
| G7 | ✓ | — | ✓ | 87.04 | **85.00** | 86.01 | 91.32 | 68.54 | 50.82 |
| G8 (Full) | ✓ | ✓ | ✓ | **93.11** | 81.00 | **86.63** | **91.84** | 69.92 | 49.86 |

- **Benchmark chính (Table 3 TrashCan / Table 4 DeepTrash)**: OURS đạt `91.84% mAP50 / 69.92% mAP50:95` (`28.87M`, `21.98 GFLOPs`) trên TrashCan; `86.23% / 55.06%` trên DeepTrash.

---

## 3. Hạn chế & Đánh giá chuyển giao sang RF-DETR-M (640×640, Nguyên liệu nấu ăn)

- **Bất cập phương pháp trong PDF**: Chỉ chạy 1 seed (`42`), Optuna tune riêng cho mô hình cải tiến trên `384×384`, baseline RF-DETR yếu bất thường (`60.53`), và **G5 (MFA+QAR) vượt G8 (Full)** trên `mAP50:95` (`70.39` vs `69.92`), tức UFFR làm giảm `-0.47` ở IoU khắt khe.
- **Kết quả thực tế trong repo**:
  - `QAR-only` (`experiments/v1/qar_only`): `0.8764` vs baseline `0.8815` (`-0.0051`).
  - `MFA` trong các tổ hợp `v2`: không giúp vượt `0.8815`.
  - `UFFR`: Không phù hợp ảnh thực phẩm sạch/tương phản cao (`alpha_low=0.95, alpha_high=1.55` thiết kế cho nước đục). **Kết luận: Không dùng tiếp UFFR.**
