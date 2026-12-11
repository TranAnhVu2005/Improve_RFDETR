# RF-DETR: Neural Architecture Search for Real-Time Detection Transformers

- **Nguồn PDF gốc**: [`2511.09554v2.pdf`](../pdf/2511.09554v2.pdf)
- **Tác giả**: Isaac Robinson, Peter Robicheaux, Matvei Popov (Roboflow); Deva Ramanan, Neehar Peri (Carnegie Mellon University)
- **Hội nghị / Mã số**: **ICLR 2026** | `arXiv:2511.09554v2 [cs.CV]` (03/02/2026, 24 trang)
- **Vai trò trong dự án**: Tài liệu nền tảng giải thích kiến trúc **RF-DETR-Medium** (mô hình baseline đạt `mAP50-95 = 0.8815` trong đề tài `TSV2026-122`).

---

## 1. Kiến trúc cốt lõi (Section 3, Fig. 2, Appendices A & L)

RF-DETR hiện đại hóa **LW-DETR** (Chen et al., 2024) để hỗ trợ **weight-sharing Neural Architecture Search (NAS)** theo tư tưởng Once-for-All (OFA):

1. **Backbone DINOv2 + Windowed Attention**:
   - Thay thế CAEv2 của LW-DETR bằng **DINOv2** (12 lớp ViT encoder, patch size pretrain 14): **DINOv2-S** cho RF-DETR-N/S/M/L và mọi bản Seg; **DINOv2-B** cho XL/2XL/Max.
   - Tổ chức thành 4 block, mỗi block gồm `2 × Windowed Encoder Layer` + `1 × Non-Windowed (Global) Encoder Layer`. Chỉ số các lớp windowed: `{0, 1, 3, 4, 6, 7, 9, 10}`.
   - **Xử lý CLS token (Appendix L)**: Nhân bản CLS token cho từng window; ở lớp global, các CLS token của mọi window chú ý lẫn nhau và mọi token khác chú ý tới toàn bộ CLS token. Tốt nhất với **2 windows** (nhiều window làm giảm tốc độ do nhân bản CLS token).
2. **Multi-Scale Projector**:
   - Dùng **LayerNorm** thay cho BatchNorm để hỗ trợ gradient accumulation trên GPU phổ thông.
   - Trong `rfdetr==1.11.2` (cấu hình Medium), projector hợp nhất các tap của DINOv2 thành **1 mức không gian duy nhất P4** (stride 16, `40×40` ở input `640×640`, 256 kênh) — **không có FPN đa tỷ lệ P3–P5 truyền thống**.
3. **Decoder & Group DETR (Fig. 2)**:
   - Huấn luyện với **Group DETR (`group_detr = 13`)**: 13 nhóm decoder song song lúc train, cắt bỏ các nhóm phụ khi inference.
   - Tối đa 6 tầng decoder (`Self Attention -> Deformable Cross Attend -> Feed Forward`), nối tới `Class Head` và `Box Head`.
   - **Loss functions**: Paper không viết công thức tường minh; kế thừa cấu hình loss của LW-DETR (IoU-aware classification + L1 + GIoU) và áp dụng loss lên **mọi tầng decoder** (cho phép drop tầng decoder lúc inference).

---

## 2. Weight-Sharing NAS & 5 Tunable Knobs (Appendices A & L)

Không gian tìm kiếm gồm **6.468 cấu hình con** (`11 × 7 × 7 × 3 × 4`), huấn luyện bằng cách lấy mẫu ngẫu nhiên một cấu hình con ở mỗi iteration:

| Tham số (Knob) | Không gian khi Train | Không gian Search / Inference | Ghi chú kỹ thuật |
|---|---|---|---|
| **Image Resolution** | `{320, 384, ..., 960}` (11 mức, bước 64) | 11 mức | Nội suy positional embedding; resize theo batch (0.5–1.5×). |
| **Patch Size** | `{8, 10, 12, 16, 20, 24, 32}` (7 mức) | Thêm `14` (8 mức) | Nội suy kernel kiểu FlexiViT. |
| **Decoder Layers** | `6` (cố định) | `{0, 1, 2, 3, 4, 5, 6}` | Drop tầng lúc inference (bỏ tầng cuối giảm ~10% latency, giảm ~2 AP). |
| **Windows / Block** | `{1, 2, 4}` | `{1, 2, 4}` | 2 windows tối ưu cho DINOv2. |
| **Query Tokens** | `300` (cố định) | `{50, 100, 200, 300}` | Cắt bớt ở inference theo max sigmoid class logit ở encoder. |

**Siêu tham số pretrain O365 trong paper (Appendix A)**: `lr = 1e-4` (không dùng cosine LR hay warmup, chỉ dùng EMA), per-layer LR decay `0.8` trên DINOv2, `batch_size = 128`, `grad_clip = 0.1`, augmentation chỉ dùng horizontal flip + random crop.

---

## 3. Cấu hình & Kết quả chuẩn của RF-DETR-Medium (Tables 1, 2, 4, 5, 7)

- **Cấu hình RF-DETR-M trên COCO (Table 7)**: Backbone `DINOv2-S`, Resolution `576`, Patch Size `16`, Windows `2`, Decoder Layers `4`, Queries `300`.
- **COCO val2017 (Tables 1 & 2, TensorRT 10.4 FP16 trên T4)**:
  - **RF-DETR (M)**: `33.7M` Params, `78.8` GFLOPs, `4.4 ms` (`20.5 ms` FP32), **54.7 AP** (`73.5 AP50`, `59.2 AP75`, `36.1 AP_S`, `59.7 AP_M`, `73.8 AP_L`).
  - So sánh cùng bảng: LW-DETR (M) `52.6 AP`, D-FINE (M) `55.0 AP` (`5.4 ms`), RT-DETR (R18) `49.0 AP`, YOLOv11 (M) `48.3 AP`.
- **RF100-VL (Tables 4 & 18)**: `RF-DETR (M)` NAS đạt `61.7 AP`, thêm post-NAS fine-tuning tăng lên **62.0 AP** (`88.1 AP50`, `67.1 AP75`), vượt D-FINE M (`60.6`), LW-DETR M (`59.8`), RT-DETR M (`59.6`).

---

## 4. Ý nghĩa trực tiếp cho bài toán cải tiến RF-DETR-M (640×640, Nguyên liệu nấu ăn)

1. **Lý do các khối neck CNN nặng (như AFPN) thất bại ở nhánh v2**: RF-DETR-M chỉ có **một mức P4** từ DINOv2-S và biểu diễn đã được pretrain rất mạnh trên Objects-365 + COCO. Chèn khối CNN đa tỷ lệ khởi tạo ngẫu nhiên vào trước projector phá vỡ phân bố đặc trưng pretrained của DINOv2.
2. **Độ trễ & Tham số**: Mọi nhánh gắn thêm vào forward graph phải được khởi tạo bằng 0 (`zero-init residual`) hoặc rất nhẹ để không làm tụt baseline `0.8815`.
