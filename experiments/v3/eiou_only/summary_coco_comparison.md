# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 09/12/2026 16:54:41
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `2fe24572f0d0779fb5b3d09911a21a493a0ce7dae00b084f377b6534cc6b5ddb`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v3 EIoU | 0.9785 | 0.9680 | 0.9733 | 0.9870 | 0.8754 | 0.9562 | 0.9144 | 10 | 39.09 | 33.60 | 20.11 | 49.73 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
