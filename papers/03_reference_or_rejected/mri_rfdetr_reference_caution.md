# Brain Tumor MRI RF-DETR (Cảnh báo độ tin cậy — Không sử dụng số liệu)

- **Nguồn PDF gốc**: [`s41598-026-73522-7_reference (1).pdf`](../pdf/s41598-026-73522-7_reference%20(1).pdf)
- **Tác giả**: Arshad Hashmi et al. (King Abdulaziz University)
- **Tạp chí / DOI**: *Scientific Reports* (Article in Press, 07/10/2026) | DOI: [`10.1038/s41598-026-73522-7`](https://doi.org/10.1038/s41598-026-73522-7)

---

## 1. Đề xuất trong bài (Eqs. 4–10, Sec. "Explainable Attention")

1. **Multi-Scale Feature Fusion (trước encoder)**: Chiếu $L=3$ feature maps qua conv $1\times1$ về kênh $C$, resize bilinear về kích thước $(H, W)$, tổng có trọng số chuẩn hóa softmax $\alpha_l = \exp(\beta_l) / \sum_k \exp(\beta_k)$ rồi qua `Conv3×3 -> BN -> ReLU`.
2. **Explainable Attention**: Trích xuất post-hoc trọng số cross-attention từ tầng decoder cuối, lấy trung bình qua các head và phủ heatmap lên ảnh MRI (kèm occlusion sensitivity `32×32`).

---

## 2. Các bất thường nghiêm trọng xác minh từ PDF (Lý do loại)

1. **Link dữ liệu sai hoàn toàn (p.33)**: Mục *Consent for publication* trỏ tới Roboflow dataset `certificate-forgery-detection-avxar` (nhận diện giả mạo chứng chỉ) thay vì MRI u não; *Data availability* trỏ tới `type-of-tumor/dataset/6` không khớp tên dataset trong bài.
2. **Mâu thuẫn Detection vs. Segmentation**: Công thức bài toán (Eq. 1, p.3) dùng segmentation mask $M_i$, nhưng p.7 khẳng định dataset chỉ có 2D bounding box.
3. **Mâu thuẫn kiến trúc ngay trên cùng trang 17–18**: Đoạn 4 ghi `RF-DETR-Nano, 25 epochs, 2 decoder layers`, đoạn 5 & Table 3 ghi `ResNet-50 backbone, 30 epochs, 6 encoder + 6 decoder layers` (RF-DETR thật dùng DINOv2 ViT).
4. **4 con số mAP@0.5 mâu thuẫn nhau**: `0.9432` (val, Tables 4/7), `0.8716` (test, Tables 4/7), `0.843` (Tables 9/10), và `0.83` (Table 8).
5. **Nghịch lý Ablation**: Explainable attention chỉ mô tả là trích xuất heatmap post-hoc (p.15, 29), không sửa forward pass, nhưng Table 9 lại báo tăng `+0.042` mAP@0.5 khi bật riêng nó.
6. **Còn nguyên prompt phản biện chưa biên tập** ở p.8 & p.17 và lỗi text AI trong Fig. 1–2 (`"MRI aimes"`, `"calas labels"`).
- **Kết luận**: Không dùng để thiết kế module hay trích dẫn số liệu.
