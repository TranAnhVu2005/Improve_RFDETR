# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 13/12/2026 11:10:12
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `d51959108c02f350b3d10b12c54fe0f64bee611a4250621597f3336c60230b11`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v4 FDR + DGQP/QAR (Single EMA) | 0.9602 | 0.9749 | 0.9675 | 0.9860 | 0.8748 | 0.9543 | 0.9172 | 10 | 39.12 | 33.70 | 20.09 | 49.78 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
