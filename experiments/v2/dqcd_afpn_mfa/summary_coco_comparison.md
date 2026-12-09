# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 21/11/2026 11:02:43
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `7ef624fd3faea3f85aa3c92d9e89c58e0e36c69a2f2b4817d738df1b6df2fc1e`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium | 0.9738 | 0.9706 | 0.9722 | 0.9864 | 0.8650 | 0.9480 | 0.9055 | 10 | 85.02 | 54.26 | 26.44 | 37.82 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
