# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 11/11/2026 02:09:22
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `7a87518f83b6af2f4363f8a704060f2a2bb2006c35906604b7f0600700159bbe`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium | 0.9784 | 0.9716 | 0.9750 | 0.9873 | 0.8688 | 0.9525 | 0.9086 | 10 | 91.89 | 58.55 | 53.11 | 18.83 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
