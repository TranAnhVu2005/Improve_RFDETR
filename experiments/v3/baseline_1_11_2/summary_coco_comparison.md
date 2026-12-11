# BẢNG TỔNG HỢP SO SÁNH CÁC MÔ HÌNH OBJECT DETECTION (COCO BENCHMARK)

- **Đề tài**: Nghiên cứu khoa học - Nhận diện nguyên liệu nấu ăn (32 lớp)
- **Thời gian**: 10/12/2026 08:24:46
- **Chuẩn đánh giá**: pycocotools COCOeval, 1481 ảnh, protocol `2f9d18fafb6c5ba89c4cac6efe3cf2966b687ea6a5075a3c518ad9bf90bb77c4`
- **P/R/F1**: suy ra từ COCOeval matches tại conf=0.55, IoU=0.5; các cột mAP/AR là COCO metrics.

| Mô hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | mAP@75 | AR@100 | Patience | GFLOPs | Parameters | Latency | FPS | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Medium (Baseline rfdetr 1.11.2) | 0.9801 | 0.9716 | 0.9759 | 0.9866 | 0.8783 | 0.9561 | 0.9161 | 10 | 39.09 | 33.60 | 20.66 | 48.40 | Hoàn tất đánh giá |

*Ghi chú: Không đồng nhất Precision/Recall tại một ngưỡng cố định với COCO AP/AR tích phân.*
