# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 16/12/2026 05:26:22
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `d51959108c02f350b3d10b12c54fe0f64bee611a4250621597f3336c60230b11`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v5 WIoU-v3 (Matcher+Loss) + EMA Soup | 0.9723 | 0.9775 | 0.9749 | 0.9886 | 0.8832 | 0.9589 | 0.9177 | 10 | 39.09 | 33.60 | 19.45 | 51.42 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
