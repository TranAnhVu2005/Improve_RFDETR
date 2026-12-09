# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 22/11/2026 12:51:40
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `7ef624fd3faea3f85aa3c92d9e89c58e0e36c69a2f2b4817d738df1b6df2fc1e`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium | 0.9760 | 0.9670 | 0.9715 | 0.9849 | 0.8676 | 0.9503 | 0.9082 | 10 | 76.56 | 49.12 | 28.03 | 35.68 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
