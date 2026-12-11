# Spectral-DETR: DAFD, DQCD, LUE và SCU

- **Nguồn PDF gốc**: [`jimaging-12-00401-v2.pdf`](../pdf/jimaging-12-00401-v2.pdf)
- **Tác giả**: Song et al.
- **Tạp chí / DOI**: *Journal of Imaging* 12(9):401 | DOI: [`10.3390/jimaging12090401`](https://doi.org/10.3390/jimaging12090401)
- **Nền tảng trong paper**: RF-DETR Base (DINOv2-Small, 4 taps từ blocks `2, 5, 8, 11`, input `560×560`, 3 decoder layers, `num_queries=300`, `group_detr=13`, 75 epochs, AdamW `lr=1e-4`, `batch_size=12`).

---

## 1. Vị trí chèn & Công thức chính xác theo PDF

### 1.1 DAFD — Degradation-Aware Frequency Decomposition (Sec. 3.2, Eqs. 1–10)
- **Vị trí**: Áp dụng lên 4 encoder taps trước multi-scale projection.
- Dùng `rfft`, 3 dải tần Gaussian học được với tâm khởi tạo `[0.10, 0.35, 0.60]` và độ rộng `[0.12, 0.18, 0.25]`:
  $$\tilde{c}_k = 0.6 \sigma(c_k) + 0.05 \in [0.05, 0.65], \quad \tilde{w}_k = 0.3 \sigma(w_k) + 0.05 \in [0.05, 0.35] \quad \text{(Eq. 3)}$$
  $$M_k(u, v) = \exp\!\left(-\frac{(r(u,v) - \tilde{c}_k)^2}{2\tilde{w}_k + \epsilon}\right), \quad k \in \{0, 1, 2\} \quad \text{(Eq. 4)}$$
- Mỗi dải qua FiLM `SceneEncoder_k(A_k)` (`A_k = log(1 + |F_k|)`) và gate `G_k` khởi tạo `logit(0.8)`, tái dựng bằng `irfft`, ghép `Conv1×1` zero-init rồi cộng residual:
  $$f_{\text{out}} = f + \alpha f_{\text{fused}} \quad (\alpha = 0.15) \quad \text{(Eq. 9)}$$
  $$L_{\text{sparsity}} = \frac{1}{3} \sum_{k=0}^{2} (\mathbb{E}[G_k] - 0.8)^2 \quad (\lambda_{\text{sparsity}} = 10^{-5}) \quad \text{(Eq. 10)}$$

### 1.2 DQCD — Degradation-Adaptive Query Contrastive Denoising (Sec. 3.3, Eqs. 11–14)
- **Vị trí**: **Training-only loss** trên L2-normalized embedding `h_i` của các matched queries ở tầng decoder cuối (0% chi phí inference).
- **Nhiệt độ (có nhánh fallback tường minh khi tắt DAFD)**:
  $$\bar{g} = \frac{1}{3}\sum_{k=0}^{2} \mathbb{E}[G_k], \quad \tau = \tau_{\text{base}} \cdot m, \quad m = \begin{cases} 0.5 + 1.0 \cdot \bar{g}, & \text{nếu bật DAFD,} \\ 1.0, & \text{ngược lại.} \end{cases} \quad \text{(Eqs. 11–12)}$$
  *(Với $\tau_{\text{base}} = 0.15$: khi tắt DAFD, dùng fixed-temperature $\tau = 0.15$.)*
- **Positives ($P_i$)**: Cross-layer positives (cùng query ở các tầng decoder trước) + Same-class positives (query matched cùng lớp trong batch).
- **Hard Negatives ($N_i$)**: Top $K=128$ unmatched queries trong cùng ảnh, xếp hạng theo $h_i^\top h_n + 0.25 a_n$ với độ mơ hồ $a_n = 1 - |p_{n,1} - p_{n,2}|$.
- **InfoNCE Loss (Eqs. 13–14)**: $\lambda_{\text{DQCD}} = 0.08$, bằng `0` trước epoch 8 rồi warmup tuyến tính trong 5 epochs.

### 1.3 LUE + SCU — Uncertainty-Weighted Localization (Sec. 3.4, Eqs. 15–27)
- **LUE (Eqs. 15–24)**: Head MLP 3 tầng dự đoán 4 log-variance $\log \sigma^2 \in \mathbb{R}^4$ (khởi tạo weight=0, bias=`-5.0`).
  - Chuẩn hóa batch-centered và clamp về `[-1.5, 1.1]`: $p = \exp(-\text{clamp}(\widetilde{\log \sigma^2}, -1.5, 1.1)) \in [0.33, 4.48]$, $\hat{p} = p / (\mathbb{E}[p]+\epsilon)$.
  - Ngưỡng diện tích thích nghi cho đối tượng nhỏ/vừa:
    $$\tau_{\text{area}} = \text{clamp}\!\left(3.0 \cdot \text{median}(\{w_j h_j\}_{j=1}^{N_{\text{pos}}}),\; 0.02,\; 0.15\right), \quad m_j = \mathbb{I}[w_j h_j < \tau_{\text{area}}] \quad \text{(Eq. 19)}$$
  - Pha trộn L1 có trọng số với L1 chuẩn theo warmup $\rho = \min(1, \text{epoch}/T_{\text{warmup}})$ ($T_{\text{warmup}}=15$), giữ nguyên GIoU; calibration loss `L_unc` dùng `SmoothL1(delta=0.5)` trên target `clamp(log(sg(|b_pred - b_gt|) + eps), -7, 0)` với hệ số `0.5`.
- **SCU (Eqs. 25–27)**: Hiệu chuẩn mean log-variance $\overline{\log \sigma_j^2}$ theo độ lệch tâm hình học:
  $$s_j = \exp\!\left(-\frac{\|c_j^{\text{pred}} - c_j^{\text{gt}}\|_2}{\max(w_j^{\text{gt}}, h_j^{\text{gt}})/2}\right), \quad t_j^{\text{cal}} = -1.5 s_j - 4.2 \quad \text{(Eqs. 25–26)}$$
  $$L_{\text{SCU}} = \frac{\rho}{N_{\text{pos}}} \sum_{j=1}^{N_{\text{pos}}} m_j \left(\overline{\log \sigma_j^2} - \text{sg}(t_j^{\text{cal}})\right)^2 \quad (\lambda_{\text{SCU}} = 0.1) \quad \text{(Eq. 27)}$$
- **Tổng hợp Loss (Eq. 28)**: Trọng số `cls=2.0, bbox=5.0, giou=5.0, unc=0.5, SCU=0.1, DQCD=0.08, sparsity=1e-5`.

---

## 2. Kết quả chính trong PDF (Tables 1, 2, 3, 5, 6)

- **Mine-Objects Test (Table 1, 3.081 ảnh, 14 lớp)**: Spectral-DETR đạt `0.917 AP@0.5 / 0.493 AP@0.5:0.95` (vượt YOLOv9m `0.901 / 0.485`).
- **Mine-Objects Validation Ablation (Table 5)**:
  - Baseline RF-DETR: `0.472 AP@0.5:0.95` (`0.883 AP@0.5`)
  - `+ DAFD`: `0.476` | `+ DQCD`: `0.474` | `+ SCU+LUE`: `0.477` | **Full**: `0.486` (`0.913 AP@0.5`).
  - Coupling control (Table 6): Adaptive `0.485` vs Fixed $\tau=0.15$ `0.483` (`-0.002`).
- **ExDark Val (Table 3)**: Baseline `0.518` → `+DAFD` `0.540` → `+DQCD` `0.522` → `+SCU+LUE` `0.526` → Full `0.563`.

---

## 3. Đánh giá chuyển giao & Kết quả thực tế trong repo

- Các kỹ thuật training-only đã thử riêng lẻ trên tập nguyên liệu nấu ăn (`common-coco-v7-640-b1`, baseline `0.8815`):
  - `SCU-only` (`experiments/v1/scu_only`): `0.8791` (`-0.0024`)
  - `DQCD-only` (`experiments/v1/dqcd_only`): `0.8784` (`-0.0031`, nhưng `mAP50=0.9873`, `F1=0.9765`)
  - `LUE-only` (`experiments/v1/lue_only`): `0.8745` (`-0.0070`)
- **Lý do không tạo đột phá trên tập thực phẩm**: LUE/SCU giới hạn tác động trong mask $m_j$ ($\tau_{\text{area}} \le 0.15$) thiết kế cho đối tượng nhỏ/mờ trong hầm mỏ, trong khi tập thực phẩm của đề tài có `AP_small = -1` (không có vật thể nhỏ) và ảnh rõ nét.
