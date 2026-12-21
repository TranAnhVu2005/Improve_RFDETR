# Giải Thích Dễ Hiểu Về 2 Kỹ Thuật Cải Tiến `RF-DETR-Medium` (`v5`)

> Tài liệu này dùng để đọc lại nhanh trước khi bảo vệ đề tài `TSV2026-122` hoặc khi viết báo. Hai kỹ thuật được dùng trong phiên bản cuối cùng:
> 1. **Wise-IoU v3 (`WIoU-v3`) đồng bộ với `HungarianMatcher`** (*Tong et al., 2023*, `arXiv:2301.10051`) — cài trong [`training/rfdetr_v5_wiou_patch.py`](../training/rfdetr_v5_wiou_patch.py)
> 2. **Validation-guided EMA Greedy Weight Soup** (*Wortsman et al., ICML 2022*, `arXiv:2203.05482`) — cài trong [`training/train_improve_v5.py`](../training/train_improve_v5.py)

---

## 1. `RF-DETR-Medium` gốc học như thế nào? (So sánh trực tiếp với bản `v5`)

Khi mô hình học trên 1 tấm ảnh (ví dụ ảnh có **1 quả cà chua** và **1 bó hành lá**):
1. Mô hình đoán ra **`300` khung (bounding box)** ở khắp nơi trên ảnh.
2. **`HungarianMatcher` (người chọn bài / ghép cặp)**: trong `300` khung đoán đó, chọn đúng **1 khung ghép với cà chua** và **1 khung ghép với hành lá** (`298` khung còn lại coi là nền/rác).
3. **`SetCriterion.loss_boxes` (người chấm điểm phạt)**: sau khi ghép cặp xong, tính xem khung đoán lệch bao nhiêu so với khung nhãn thật để cập nhật trọng số mạng.

> **Điểm mấu chốt:** Mình **không tạo mới** `HungarianMatcher` hay kiến trúc mạng — mình chỉ **thay công thức `GIoU` bên trong 2 bước trên bằng `WIoU`**.

### Bảng so sánh từng thành phần: Bản gốc vs Bản `v5`

| Bước / Thành phần | `RF-DETR-Medium` gốc (`1.11.2`) | Bản cải tiến `v5` (`WIoU-v3`) |
|---|---|---|
| **Kiến trúc mạng (Backbone / Decoder)** | `RFDETRMedium` chuẩn (`33.60M` Params) | **Giữ nguyên 100%** |
| **Matcher — Điểm phân loại (class)** | Classification cost | **Giữ nguyên** |
| **Matcher — Sai số tọa độ L1** | `cx, cy, w, h` L1 cost | **Giữ nguyên** |
| **Matcher — Độ khớp hình học hộp** | **`-GIoU`** | **`-WIoU-v1`** (thêm chú ý khoảng cách tâm) |
| **Loss hộp — `loss_bbox` (L1)** | L1 loss | **Giữ nguyên** |
| **Loss hộp — Loss chồng lấp** | **`1 - GIoU`** | **`WIoU-v3`** (`r · R_WIoU · (1 - IoU)`) |

---

## 2. Kỹ thuật 1: `Wise-IoU v3` đồng bộ `HungarianMatcher`

### A. Điểm yếu của `GIoU` gốc trên bộ ảnh của đề tài
Khi gán nhãn thủ công trên Roboflow:
- Có ảnh **rất dễ** (1 củ cà rốt trên nền trống) → mô hình đã đoán chuẩn ~98%.
- Có ảnh **độ khó trung bình** (quả cà chua cỡ vừa, hơi bị che một góc bởi bó rau) → đây là nhóm **đáng học nhất** để mô hình giỏi lên.
- Có ảnh **lệch nhãn / ngoại lai (outlier)** (bó hành lá tỏa dài hoặc xếp chồng, người vẽ hộp bị rộng quá hoặc hụt lá) → nhãn thật vốn có sai lệch biên nhẹ.

`GIoU` cũ luôn **phạt đơn điệu** (lệch càng nhiều → phạt càng nặng). Vì vậy, các hộp bị lệch nhãn nặng lại sinh ra lực kéo (gradient) rất lớn, làm mô hình mất tập trung khỏi nhóm nguyên liệu cỡ vừa.

### B. Cơ chế 2 lớp của `WIoU-v3`

#### Lớp 1: Chú ý khoảng cách tâm (`WIoU-v1`)
Nhân thêm hệ số khoảng cách giữa tâm hộp dự đoán $(x_s, y_s)$ và tâm hộp nhãn thật $(x_t, y_t)$:

$$R_{\text{WIoU}} = \exp\!\left(\frac{(x_s - x_t)^2 + (y_s - y_t)^2}{(w_g^2 + h_g^2)^*}\right), \qquad \mathcal{L}_{\text{WIoU-v1}} = R_{\text{WIoU}} \cdot (1 - \text{IoU})$$

- $w_g, h_g$ là chiều rộng và chiều cao của khung bao nhỏ nhất chứa cả hai hộp.
- Dấu $^*$ nghĩa là `detach()` (tách gradient) để tránh tối ưu chậm.
- **Ví dụ dễ hiểu:** nếu 2 khung cùng có `IoU = 0.70` (`L_IoU = 0.30`):
  - Tâm nằm sát nhau → $R_{\text{WIoU}} \approx 1.01$ → phạt nhẹ `0.303`.
  - Tâm trượt xa nhau → $R_{\text{WIoU}} \approx 1.40$ → phạt nặng `0.420` để ép tâm kéo về giữa vật thể.

#### Lớp 2: Hệ số hội tụ động không đơn điệu (`WIoU-v3`)
Mô hình theo dõi một giá trị trung bình trượt gọi là **mức sai IoU trung bình của quá trình train** ($\overline{\mathcal{L}_{\text{IoU}}}$, ví dụ đang ở mức `0.15`). Với từng hộp, tính độ lệch tương đối $\beta$ và hệ số phạt $r$ (trong code dùng $\alpha = 1.9$, $\delta = 3.0$, kẹp $r \in [0.1, 2.5]$):

$$\beta = \frac{\mathcal{L}_{\text{IoU}}^*}{\overline{\mathcal{L}_{\text{IoU}}}}, \qquad r = \frac{\beta}{\delta \, \alpha^{\beta - \delta}}, \qquad \mathcal{L}_{\text{WIoU-v3}} = r \cdot \mathcal{L}_{\text{WIoU-v1}}$$

| Loại hộp trong ảnh | Sai số (`L_IoU`) | `beta` (`L_IoU / 0.15`) | Hệ số phạt `r` | Ý nghĩa thực tế |
|---|---:|---:|---:|---|
| **Hộp quá dễ** (thuộc lòng rồi) | `0.03` | `0.2` | nhỏ (`~0.42`) | Bớt tốn công học lại thứ đã giỏi |
| **Hộp độ khó trung bình** (cỡ vừa, hơi khuất) | `0.45` | `3.0` | **lớn nhất (`1.00`)** | **Dồn lực học tinh nhất** vào nhóm này |
| **Hộp quá lệch / nghi vẽ nhãn lỗi** | `0.90` | `6.0` | **tự giảm (`~0.29`)** | Giảm phạt để **không học theo nhãn lỗi** |

Đường cong `r` đi từ **thấp → đỉnh tại `beta = 3.0` → hạ xuống lại** nên được gọi là **không đơn điệu (non-monotonic)**.

### C. Tại sao phải đồng bộ `HungarianMatcher`?
- `HungarianMatcher` là người **chọn bài vào vòng trong** (chọn 1 trong 300 khung đoán đại diện cho mỗi vật thể).
- `SetCriterion.loss_boxes` là người **chấm điểm vòng chung kết** (tính lỗi để cập nhật trọng số).
- Nếu đổi hàm loss sang `WIoU` mà vẫn để matcher chấm bằng `GIoU`, hai bên bị **lệch tiêu chí nhau**. Vì vậy code thay chi phí `-GIoU` trong matcher bằng **`-pairwise_wiou_v1_similarity`** để cả hai bước thống nhất cùng một thước đo hình học.

---

## 3. Kỹ thuật 2: `EMA Greedy Weight Soup` (Trung bình hóa trọng số tham lam)

### A. Vấn đề nếu chỉ giữ duy nhất 1 file `best.pth`
Khi train 30–40 epoch, mỗi epoch cho ra 1 bộ trọng số hơi khác nhau:
- Epoch này (`best.pth`) có điểm Val tổng thể cao nhất, bắt tốt rau củ cỡ vừa.
- Epoch lân cận (`last_ema.pth`, `checkpoint_19.ckpt`, `checkpoint_14.ckpt`) hơi thấp hơn một chút nhưng lại ổn định hơn trên thịt/cá cỡ lớn hoặc ảnh tối.

Nếu chỉ chọn 1 file `best.pth`, ta bỏ phí thế mạnh bổ trợ của các checkpoint lân cận.

### B. Cách hoạt động từng bước (chỉ dùng tập Validation, không chạm tập Test)
1. **Lấy điểm neo (`anchor`):** chấm `best.pth` trên tập **Validation** (ghi `val_mAP@50-95`).
2. **Xếp hạng ứng viên:** gom các checkpoint cùng lần chạy (`last_ema.pth`, `checkpoint_best_regular.pth`, `last.ckpt`, `checkpoint_*.ckpt`), bỏ trùng, chấm từng file trên tập **Validation**, chọn **top-5** tốt nhất.
3. **Gộp tham lam (Greedy averaging):**
   - Khởi đầu `soup = best.pth` ($n = 1$).
   - Lần lượt thử cộng trung bình cộng theo từng con số trọng số (chỉ lấy trung bình các tensor số thực):
     $$W_{\text{trial}} = \frac{n \cdot W_{\text{soup}} + W_{\text{cand}}}{n + 1}$$
   - Chấm `W_trial` trên tập **Validation**:
     - Nếu `val_mAP@50-95` **tăng** → **giữ lại** ($W_{\text{soup}} \leftarrow W_{\text{trial}}$, $n \leftarrow n + 1$).
     - Nếu **không tăng** → **bỏ qua**, thử ứng viên tiếp theo.
4. **Lưu thành đúng 1 file duy nhất `best_soup.pth`**.

**Ví dụ thực tế từ log chạy `v5` (`seed = 42`):**
- `best.pth` (gốc): `0.8749`
- `+ last_ema.pth`: **`0.8778`** (tăng → giữ)
- `+ checkpoint_19.ckpt`: **`0.8784`** (tăng → giữ)
- `+ checkpoint_14.ckpt`: **`0.8785`** (tăng → giữ)

---

## 4. Vì sao `0%` chi phí suy luận & Kết quả thực tế

### Vì sao không tăng `Parameters` hay `GFLOPs`?
- **`WIoU-v3 + HungarianMatcher`** chỉ chạy trong lúc **huấn luyện** để sửa chính `33.60M` trọng số sẵn có; khi suy luận trên app, cả matcher lẫn hàm loss đều **không được gọi**.
- **`EMA Greedy Weight Soup`** gộp các trọng số lại từ trước vào **1 file `best_soup.pth` duy nhất** (khác với *Ensemble* phải chạy nhiều model song song chậm gấp nhiều lần).
- Do đó khi triển khai, ứng dụng vẫn chỉ chạy đúng **1 mô hình `RFDETRMedium` chuẩn (`33.60M` Params, `39.09` GFLOPs)**.

### Bảng Ablation 2×2 (`seed = 42`, tập Test `1.481` ảnh, `rfdetr==1.11.2`)

| Cấu hình | mAP@50 | mAP@50–95 | AP_medium | AP_large | Params / GFLOPs |
|---|---:|---:|---:|---:|---|
| Baseline (`rfdetr==1.11.2`) | 0.9866 | 0.8783 | 0.7745 | 0.8861 | 33.60M / 39.09 |
| `+ EMA Greedy Weight Soup` | 0.9880 | 0.8806 (`+0.0023`) | 0.7721 | 0.8887 | 33.60M / 39.09 |
| `+ Wise-IoU v3 (Matcher+Loss)` | 0.9872 | 0.8780 (`-0.0003`) | **0.7917** | 0.8856 | 33.60M / 39.09 |
| **`+ WIoU-v3 + EMA Soup` (đề xuất)** | **0.9886** | **0.8832 (`+0.0049`)** | **0.7906** | **0.8900** | **33.60M / 39.09** |

- **3 seeds (`42, 7, 123`):** thắng **3/3 seeds** — `mAP@50–95` trung bình tăng từ **`87.92% ± 0.09%` → `88.25% ± 0.16%` (`+0.33%`)**, `AP_medium` tăng **`76.75% → 78.33%` (`+1.59%`)**, bản cao nhất **`seed = 7` đạt `88.36%`**.
- **Paired Bootstrap (`seed = 42`, 2.000 lần):** `95% CI = [+0.19%, +0.79%]`, `p = 0.0015` (99.85% lần lặp thắng).

---

## 5. Bộ 4 câu trả lời ngắn gọn để nhớ nhanh khi bảo vệ

1. **“Bản gốc xử lý thế nào khi chưa có WIoU-v3?”**
   → *Bản gốc dùng `GIoU` cho cả `HungarianMatcher` lẫn `SetCriterion.loss_boxes`. Bản cải tiến giữ nguyên kiến trúc mạng, `class loss` và `L1 loss`, chỉ thay đồng bộ `GIoU → WIoU` ở cả 2 bước.*
2. **“WIoU-v3 khác GIoU chỗ nào?”**
   → *GIoU phạt đơn điệu theo diện tích thừa, dễ bị nhiễu bởi hộp gán nhãn thủ công lệch biên. WIoU-v3 thêm chú ý khoảng cách tâm và hệ số động không đơn điệu để giảm phạt cả hộp quá dễ lẫn hộp quá lệch, dồn lực học vào nhóm nguyên liệu cỡ vừa.*
3. **“EMA Greedy Weight Soup có phải Ensemble chạy nhiều model không?”**
   → *Không. Nó lấy trung bình trọng số của các checkpoint tốt nhất (chỉ kiểm tra trên tập Validation) và lưu thành đúng 1 file `best_soup.pth` duy nhất.*
4. **“Tại sao dùng cả 2 kỹ thuật mà số tham số vẫn là 33.60M?”**
   → *Vì không thêm layer hay nhánh mạng nào mới: WIoU chỉ đổi cách tính lỗi lúc train, còn Weight Soup gộp trọng số vào 1 model duy nhất → **0% chi phí suy luận tăng thêm**.*
