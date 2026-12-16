# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 16/12/2026 11:22:03
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `46745c747ae11026de651e4bc32aa865d12264d9ad2ae39e00e77e9ed6c48f27`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium (Baseline 1.11.2, seed=123) | 0.9752 | 0.9668 | 0.9710 | 0.9869 | 0.8801 | 0.9576 | 0.9165 | 10 | 39.09 | 33.60 | 12.55 | 79.69 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
