# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 10/12/2026 15:24:04
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `46745c747ae11026de651e4bc32aa865d12264d9ad2ae39e00e77e9ed6c48f27`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v4 FDR + DGQP/QAR (Single EMA) | 0.9720 | 0.9496 | 0.9607 | 0.9845 | 0.8659 | 0.9505 | 0.9145 | 10 | 39.12 | 33.70 | 25.87 | 38.66 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
