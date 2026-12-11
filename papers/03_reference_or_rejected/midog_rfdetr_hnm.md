# MIDOG 2025 RF-DETR: Hard Negative Mining trên dữ liệu mô bệnh học

- **Nguồn PDF gốc**: [`2509.02599v1.pdf`](../pdf/2509.02599v1.pdf)
- **Tác giả**: Piotr Giedziun et al. (Wrocław Univ. of Science & Technology / Cancer Center Wrocław)
- **Mã số**: `arXiv:2509.02599v1 [eess.IV]` (29/08/2025, 3 trang)

---

## 1. Phương pháp & Siêu tham số chính xác theo PDF

- **Pipeline**: Dự định 2 giai đoạn (detector + classifier lọc false positive) nhưng thực tế dùng **single-stage RF-DETR** nguyên bản (không sửa kiến trúc hay hàm loss).
- **Dữ liệu & Hard Negative Mining (HNM)**:
  - Dùng MIDOG++, MITOS_WSI_CCMCT, MITOS_WSI_CMC (cắt patch `380×380 px`, chia `0.7 / 0.15 / 0.15`).
  - **HNM từ SPIDER Dataset**: Trích xuất **5.000 vùng `360×360 px` (center crop)** từ các **vùng hoại tử (necrotic areas)** đã gán nhãn ở da và vú để giảm false positive từ nhân tế bào thoái hóa giống phân bào.
- **Huấn luyện**: AdamW, cosine LR (LR khởi đầu **không nêu trong PDF**), 50 epochs, early stopping theo val `mAP50`, effective batch `32–64`, EMA decay `0.993`.
- **Kết quả (MIDOG 2025 Preliminary Test)**: **F1 = `0.789`**, **Recall = `0.839`**, **Precision = `0.746`** (tốt nhất là **RF-DETR-Large EMA** train *riêng trên MIDOG++* theo p.2).

---

## 2. Lý do loại (Không chuyển giao)

- "Hard Negative Mining" trong bài báo này là **chiến lược tuyển chọn dữ liệu ngoài (external necrotic tissue crops)** đặc thù cho mô bệnh học, **không phải** một hàm loss hay kỹ thuật mining trên decoder query của RF-DETR. Không thể áp dụng cho bộ 32 nguyên liệu nấu ăn (đã khóa fail-fast trong config).
