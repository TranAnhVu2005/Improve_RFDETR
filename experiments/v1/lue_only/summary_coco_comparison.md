# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 02/11/2026 03:06:37
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `08bbb16107fd5505d8b5d948285a87f5aa6fbee06fc447130f93da9c0e0712b8`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium | 0.9722 | 0.9673 | 0.9698 | 0.9834 | 0.8745 | 0.9528 | 0.9158 | 10 | 39.09 | 33.60 | 19.99 | 50.02 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
