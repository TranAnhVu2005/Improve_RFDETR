# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 22/11/2026 05:58:37
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `1baeea20868426a35ce7312de3a2a0224d0437cbe14f5e049e14e0ceb9a519be`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium | 0.9768 | 0.9688 | 0.9728 | 0.9872 | 0.8630 | 0.9481 | 0.9076 | 10 | 75.63 | 48.39 | 20.57 | 48.60 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
