# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 13/12/2026 11:47:33
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `d51959108c02f350b3d10b12c54fe0f64bee611a4250621597f3336c60230b11`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium + v4 Full (FDR + DGQP/QAR + EMA Soup) | 0.9636 | 0.9803 | 0.9719 | 0.9877 | 0.8800 | 0.9576 | 0.9206 | 10 | 39.12 | 33.70 | 21.07 | 47.45 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
