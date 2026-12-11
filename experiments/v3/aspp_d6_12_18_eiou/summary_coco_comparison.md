# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 09/12/2026 16:46:02
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `e37b0404487276613646f64f38d145d5c9150ebf45306015d34708af5dc226f7`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v3 ASPP (6,12,18) + EIoU | 0.9735 | 0.9688 | 0.9712 | 0.9852 | 0.8736 | 0.9503 | 0.9143 | 10 | 39.88 | 34.11 | 32.15 | 31.10 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
