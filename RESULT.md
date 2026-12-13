# Bảng Tổng Hợp Kết Quả Cải Tiến `RF-DETR-Medium` (`v3` & `v4`, `rfdetr==1.11.2`)

| Thêm cải tiến | Precision | Recall | mAP@50 | mAP@50-95 | Patience | GFLOPs | Parameters | Latency (ms/img) | FPS | Tăng/giảm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`rfdetr==1.11.2`)** | **0.9801** | **0.9716** | **0.9866** | **0.8783** | **10** | **39.09** | **33.60** | **20.66** | **48.40** | **Mốc so sánh (`0.0000`)** |
| `v4/native_soup` | 0.9782 | 0.9732 | 0.9880 | 0.8806 | 10 | 39.09 | 33.60 | 28.75 | 34.79 | Tăng (`+0.0023`, cao nhất `1.11.2`, cần thêm seed) |
| `v3/aspp_d6_12_18` | 0.9751 | 0.9706 | 0.9865 | 0.8769 | 10 | 39.88 | 34.11 | 20.00 | 49.99 | Giảm (`-0.0014`) |
| `v3/eiou_only` | 0.9785 | 0.9680 | 0.9870 | 0.8754 | 10 | 39.09 | 33.60 | 20.11 | 49.73 | Giảm (`-0.0029`) |
| `v4.1/full_single` | 0.9602 | 0.9749 | 0.9860 | 0.8748 | 10 | 39.12 | 33.70 | 20.09 | 49.78 | Giảm (`-0.0035`) |
| `v3/aspp_d6_12_18_eiou` | 0.9735 | 0.9688 | 0.9852 | 0.8736 | 10 | 39.88 | 34.11 | 32.15 | 31.10 | Giảm (`-0.0047`) |
| `v4/full_single` | 0.9720 | 0.9496 | 0.9845 | 0.8659 | 10 | 39.12 | 33.70 | 25.87 | 38.66 | Giảm (`-0.0124`) |

> **Ghi chú:**
> 1. Bảng này chỉ giữ lại các phiên bản **`v3` và `v4`** được huấn luyện và đánh giá mới trên cùng `rfdetr==1.11.2` (`common-coco-v7-640-b1`).
> 2. Theo quy tắc thống kê của dự án, `|ΔmAP@50-95| < 0.003` trên 1 seed nằm trong mức nhiễu giữa các lần train, chưa đủ kết luận cải thiện chính thức (cần ≥ 3 seeds + paired bootstrap 95% CI).
