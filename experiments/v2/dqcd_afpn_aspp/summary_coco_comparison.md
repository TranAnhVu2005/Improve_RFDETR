# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 21/11/2026 11:12:48
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `7ef624fd3faea3f85aa3c92d9e89c58e0e36c69a2f2b4817d738df1b6df2fc1e`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium | 0.9764 | 0.9721 | 0.9742 | 0.9872 | 0.8635 | 0.9479 | 0.9045 | 10 | 76.56 | 49.12 | 26.29 | 38.04 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
