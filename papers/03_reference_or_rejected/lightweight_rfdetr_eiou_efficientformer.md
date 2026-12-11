# Lightweight Real-Time RF-DETR: EIoU Loss & EfficientFormerV2

- **Nguồn PDF gốc**: [`electronics-15-02982 (1).pdf`](../pdf/electronics-15-02982%20(1).pdf)
- **Tác giả**: Zhen Hu, Ou Ou\*, Fuming Ma, Jiabao Zhao (Chengdu University of Technology)
- **Tạp chí / DOI**: *Electronics* 2026, 15, 2982 | DOI: [`10.3390/electronics15142982`](https://doi.org/10.3390/electronics15142982) (08/07/2026)
- **Nền tảng**: `RFDETRSmall` (`32.1M` params, `12.9 GFLOPs` @ `224×224`, 3 decoder layers, `group_detr=13`, train **from scratch** `Pretrain_weights=None`, 150 epochs, AdamW `lr=1e-4`, effective batch 16, seed `42`).

---

## 1. Kiến trúc & Công thức chính xác theo PDF

1. **Thay Backbone & Projector** (nhằm nhẹ hóa): Thay DINOv2 bằng **EfficientFormerV2** (4 stages $H/4 \dots H/32$) + đơn giản hóa `MultiScaleProjector` thành `1×1 Conv -> BN -> ReLU`.
2. **Thay GIoU bằng EIoU Loss (Sec. 3.3, Eqs. 1–3)**:
   $$\mathrm{IoU} = \frac{|A \cap B|}{|A \cup B|} \quad \text{(Eq. 1)}, \qquad \mathrm{GIoU} = \mathrm{IoU} - \frac{|C - (A \cup B)|}{|C|} \quad \text{(Eq. 2)}$$
   $$L_{\mathrm{EIoU}} = L_{\mathrm{IoU}} + L_{\mathrm{dis}} + L_{\mathrm{asp}} = 1 - \mathrm{IoU} + \frac{\rho^2(b, b^{gt})}{(w^c)^2 + (h^c)^2} + \frac{\rho^2(w, w^{gt})}{(w^c)^2} + \frac{\rho^2(h, h^{gt})}{(h^c)^2} \quad \text{(Eq. 3)}$$
   *(Lưu ý: PDF **không** viết công thức tường minh cho DIoU, CIoU, SIoU — chỉ trích dẫn và so sánh thực nghiệm ở Tables 8–9.)*

---

## 2. Kết quả Ablation then chốt (Tables 7, 8, 9, 11)

- **Thay Backbone bằng EfficientFormerV2 (Table 7)**: Giảm Params (`32.1M → 14.7M`) nhưng **tụt nặng độ chính xác** (`75.5 → 71.8 AP50:95`) và **chậm hơn khi inference** (`31.4 → 37.8 ms` trên RTX 4060 Ti; `43.3 → 68.8 ms` trên Jetson Orin).
- **So sánh hàm Loss giữ nguyên DINOv2 Backbone (Table 8 — 0 tham số / 0 GFLOPs tăng thêm)**:

| Loss Function | Precision | Recall | $\text{AP}_{50}$ | $\text{AP}_{50:0.5:95}$ | Latency (ms) | Params (M) | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| GIoU (baseline) | 91.3 | 90.3 | 91.5 | 75.5 | 31.4 | 32.1 | 12.9 |
| DIoU | 91.3 | 90.4 | 91.8 | 75.8 (+0.3) | 31.2 | 32.1 | 12.9 |
| CIoU | 91.8 | 90.7 | 92.1 | 76.1 (+0.6) | 32.4 | 32.1 | 12.9 |
| SIoU | 92.2 | 91.0 | 92.3 | 76.1 (+0.6) | 30.9 | 32.1 | 12.9 |
| **EIoU** | **92.5** | **91.2** | **92.8** | **76.8 (+1.3)** | **30.2** | **32.1** | **12.9** |

---

## 3. Đánh giá chuyển giao — **ƯU TIÊN CAO (Tier 1)** cho RF-DETR-M (640×640)

- **KHÔNG chuyển giao** EfficientFormerV2 (làm tụt mạnh AP và chậm hơn DINOv2).
- **ƯU TIÊN CAO — EIoU Loss**: Tách riêng phạt sai số chiều rộng $(w - w^{gt})^2 / (w^c)^2$ và chiều cao $(h - h^{gt})^2 / (h^c)^2$ giúp siết chặt biên hộp dự đoán ở ngưỡng IoU cao (`0.75–0.95`) — đánh trúng điểm nghẽn hiện tại (`mAP50=0.9863` đã bão hòa, `mAP50-95=0.8815`) mà **không tốn thêm 1 tham số hay GFLOP nào khi inference**.
- **Lưu ý khi code**: Paper train from scratch ở `224×224` với 1 seed `42`; khi đưa vào RF-DETR-M `640×640` pretrained cần kiểm tra đồng bộ cả `HungarianMatcher` cost (GIoU vs EIoU), thêm $\epsilon$ ở mẫu số $(w^c)^2, (h^c)^2$ để ổn định số học `bf16`, và kiểm chứng đa seed + paired bootstrap.
