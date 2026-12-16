# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 16/12/2026 04:25:31
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `d51959108c02f350b3d10b12c54fe0f64bee611a4250621597f3336c60230b11`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v5 WIoU-v3 (Matcher+Loss, Single EMA) | 0.9771 | 0.9726 | 0.9749 | 0.9872 | 0.8780 | 0.9550 | 0.9167 | 10 | 39.09 | 33.60 | 31.56 | 31.68 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
