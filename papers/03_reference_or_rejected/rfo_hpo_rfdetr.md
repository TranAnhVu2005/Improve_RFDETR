# RFO-Tuned RF-DETR cho kính hiển vi nước tiểu (Đã loại)

- **Nguồn PDF gốc**: [`s41598-025-11725-0.pdf`](../pdf/s41598-025-11725-0.pdf)
- **Tác giả**: Neeraj Dahiya, Arshad Hashmi et al.
- **Tạp chí / DOI**: *Scientific Reports* (2025) 15:25842 | DOI: [`10.1038/s41598-025-11725-0`](https://doi.org/10.1038/s41598-025-11725-0) (16/07/2025, 29 trang)

---

## 1. Thuật toán RFO & Phạm vi tìm kiếm theo PDF

- **Bản chất**: Outer-loop Hyperparameter Optimization (HPO), **không thay đổi kiến trúc hay loss của RF-DETR**.
- **Không gian tìm kiếm (bất nhất giữa các mục)**: Abstract ghi `{lr, decoder layers, dropout}`; Algorithm 3 (p.14) ghi `{lr, weight_decay, dropout, num_queries}`. Giá trị tối ưu tìm được **không được báo cáo** trong PDF.
- **Phương trình di chuyển RFO (Algorithm 2, p.13)**:
  $$x_{i,\text{new}} = x_i + r_1 \cdot (x_{\text{best}} - x_i) + r_2 \cdot (\text{random\_solution} - x_i), \quad r_1, r_2 \in [0, 1]$$
  *(Tham số meta: `N=20`, `T=100`.)*

---

## 2. Các lỗi nghiêm trọng xác minh từ PDF (Lý do loại)

1. **Dấu hiệu trộn kết quả Ultralytics YOLO vào bài RF-DETR**: Tables 3–6 log `train/box_loss`, `train/cls_loss`, **`train/dfl_loss`** (Distribution Focal Loss — không tồn tại trong RF-DETR) và `lr/pg0..pg2`, kèm biểu đồ chuẩn của Ultralytics YOLO (Figs. 6–12).
2. **Ba bộ số liệu mAP@0.5 mâu thuẫn nhau trong cùng 1 bài**: `0.73737` (Abstract / Table 4), `0.871` (Tables 7–9), và `0.71` (Fig. 14 — thậm chí thấp hơn Basic RF-DETR `0.88` ở Fig. 13).
3. **Sót placeholder chỉnh sửa bản thảo**: Còn nguyên câu `"The revised manuscript (page 13)..."` (p.8) và `"(Section X, page Y)"` (p.25).
- **Kết luận**: Không dùng thuật toán hay số liệu của bài này (đã khóa fail-fast `rfo.enabled: false`).
