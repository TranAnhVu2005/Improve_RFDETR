# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 10/12/2026 03:38:29
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `2f9d18fafb6c5ba89c4cac6efe3cf2966b687ea6a5075a3c518ad9bf90bb77c4`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v3 ASPP (6,12,18) | 0.9751 | 0.9706 | 0.9728 | 0.9865 | 0.8769 | 0.9551 | 0.9141 | 10 | 39.88 | 34.11 | 20.00 | 49.99 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
