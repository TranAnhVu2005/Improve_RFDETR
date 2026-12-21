# Ngữ Cảnh Dự Án & Bàn Giao Phiên Làm Việc (`TSV2026-122`)

> **Mục đích file này:** Tóm tắt cô đọng toàn bộ kết quả nghiên cứu, kiến trúc hệ thống, thông số mô hình AI đã chốt và định hướng triển khai tiếp theo để nạp nhanh vào một phiên chat mới.

---

## 1. Tổng quan đề tài & Kiến trúc 3 tầng

- **Đề tài:** *Gợi ý công thức nấu ăn dựa trên hình ảnh cho các món ăn truyền thống khu vực Đồng bằng sông Cửu Long* (Mã số: `TSV2026-122`, Trường CNTT&TT — Đại học Cần Thơ, thời gian `05/2026 – 10/2026`).
- **Dữ liệu:** `14.810` ảnh (`10.353 train / 2.976 val / 1.481 test`), `38.010` bounding boxes, `32` lớp nguyên liệu, kho tri thức `96` công thức món ăn.
- **Hệ thống gồm 4 repository tách rời:**
  1. **Model Research & Training (`improve-model-code` — repo hiện tại, đã hoàn tất):** Huấn luyện, cải tiến, đánh giá COCOeval và kiểm định thống kê cho mô hình nhận diện nguyên liệu.
  2. **Frontend (`fe_nckh` — Flutter Mobile App, branch `master`):** `https://github.com/TuiTenTruong/fe_nckh` — Chụp/tải ảnh nguyên liệu, chỉnh sửa danh sách nguyên liệu nhận diện, xem công thức gợi ý, chat với Trợ lý AI.
  3. **Backend (`be_nckh` — Flask REST API & MySQL, branch `master`):** `https://github.com/TuiTenTruong/be_nckh` — Điều phối request từ Flutter, gọi AI Service, quản lý MySQL (96 công thức) và xếp hạng độ khớp nguyên liệu.
  4. **AI Service (`food-ai-service` — FastAPI / Model Inference / RAG Qwen 2.5 / Modal Cloud, branch `main`):** Fork `https://github.com/maikhang160504/food-ai-service.git` (upstream `https://github.com/TuiTenTruong/food-ai-service.git`).

---

## 2. Mô hình AI cuối cùng đã chốt (để tích hợp vào `food-ai-service`)

- **Kiến trúc & Phiên bản:** `RF-DETR-Medium` (`rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `640×640`).
- **Kỹ thuật cải tiến (`v5`):**
  1. **Wise-IoU v3 (`WIoU-v3`, Tong et al., 2023):** Cơ chế hội tụ động không đơn điệu (`α = 1.9`, `δ = 3.0`), tích hợp đồng bộ vào cả `SetCriterion.loss_boxes` và `HungarianMatcher`.
  2. **Validation-guided EMA Greedy Weight Soup (Wortsman et al., ICML 2022):** Gộp trung bình các checkpoint EMA/epoch tốt nhất theo tiêu chí tăng `val_mAP@50-95` (không chạm tập Test).
- **Đặc tính triển khai cực kỳ thuận lợi (0% chi phí suy luận):**
  - Giữ nguyên **100% kiến trúc `RFDETRMedium` chuẩn** (`33.60M` Params, `39.09` GFLOPs).
  - File trọng số `best_soup.pth` nạp trực tiếp bằng `rfdetr==1.11.2` chuẩn (`RFDETRMedium.from_checkpoint(...)`), **không cần patch kiến trúc lúc inference**.
- **Ngưỡng vận hành mặc định:** `conf = 0.55` (IoU matching đánh giá `0.50`).
- **Danh sách 32 lớp nguyên liệu (`id 1..32`):**
  `beef, bellpepper, bittergourd, bottlegourd, broccoli, cabbage, carrot, cauliflower, chayote, chicken, chickenegg, chickenleg, chickenwin, corn, cucumber, duckegg, eggplant, garlic, ginger, jicama, okra, onion, pork, potato, pumpkin, radish, scallion, shrimp, spongegourd, sweetpotato, tofu, tomato`.

---

## 3. Kết quả thực nghiệm chuẩn hóa đã chốt (`rfdetr==1.11.2`)

### A. Ablation 2×2 (`seed = 42`, 1.481 ảnh test)
| Cấu hình | Precision | Recall | mAP@50 | mAP@50-95 | AP_medium | AP_large | Params / GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`rfdetr==1.11.2`) | 0.9801 | 0.9716 | 0.9866 | 0.8783 | 0.7745 | 0.8861 | 33.60M / 39.09 |
| `+ EMA Greedy Weight Soup` (`v4`) | 0.9782 | 0.9732 | 0.9880 | 0.8806 | 0.7721 | 0.8887 | 33.60M / 39.09 |
| `+ Wise-IoU v3 (Matcher+Loss)` (`v5`) | 0.9771 | 0.9726 | 0.9872 | 0.8780 | 0.7917 | 0.8856 | 33.60M / 39.09 |
| **`+ WIoU-v3 + EMA Soup` (đề xuất)** | **0.9723** | **0.9775** | **0.9886** | **0.8832** | **0.7906** | **0.8900** | **33.60M / 39.09** |

### B. Tổng hợp 3 seeds (`42, 7, 123`) & Paired Bootstrap (`seed = 42`, 2.000 lần)
- **Baseline (`Mean ± Std`):** `mAP@50-95 = 0.8792 ± 0.0009`, `mAP@50 = 0.9864 ± 0.0006`, `AP_medium = 0.7675 ± 0.0100`, `F1 = 0.9736 ± 0.0025`.
- **`v5/wiou_soup` (`Mean ± Std`):** **`mAP@50-95 = 0.8825 ± 0.0016`** (`+0.0033`, **thắng 3/3 seeds**: `0.8832`, `0.8836`, `0.8807`), **`mAP@50 = 0.9879 ± 0.0008`**, **`AP_medium = 0.7833 ± 0.0069`** (`+0.0159`), **`F1 = 0.9753 ± 0.0004`**.
- **Paired Bootstrap (`seed = 42` vs Baseline):** `ΔmAP@50-95 = +0.004874`, `95% CI = [+0.001887, +0.007935]`, `p = 0.0015` (99.85% lần lặp thắng).

---

## 4. Trạng thái hiện tại của `improve-model-code` (đã dọn gọn)

- **Báo cáo Word:** `docs/report/BaoCaoNCKH.docx` đã hoàn thiện theo phương án gọn (Ablation 2×2 + 3 seeds + Bootstrap + tài liệu tham khảo `[18]`–`[19]`), đã xóa toàn bộ 7 comment nháp, thống nhất mốc `05/2026`, cập nhật Mục lục & Danh mục bảng. Chỉ còn 2 dòng mẫu hành chính cho người dùng tự chốt trước khi xuất PDF (Mục 6 *Công bố khoa học* và link *Minh chứng sản phẩm* ở Phần IV).
- **File kết quả chính:** `RESULT.md` và `experiments/{v3/baseline_1_11_2*, v4/native_soup, v5/wiou_single, v5/wiou_soup*}`.
- **Unit test cục bộ:** `pytest tests/test_improve_v5.py -v` (`4 passed`).
- **Tài khoản Modal lưu checkpoint `v5`:**
  - Profile `trananhvu314159`: `/vol/checkpoints/rfdetr_v5_wiou_matcher/best_soup.pth` (`seed=42`, `0.8832`).
  - Profile mới (`\$29.99`): `/vol/checkpoints/rfdetr_v5_wiou_matcher_s7/best_soup.pth` (`seed=7`, **`0.8836`** — cao nhất) và `_s123/best_soup.pth`.

---

## 5. Việc cần làm ở đoạn chat tiếp theo

1. Clone **Frontend (`fe_nckh`)** và **Backend (`be_nckh`)** (và nếu cần cả **`food-ai-service`**) về workspace mới.
2. Kiểm tra, cấu hình biến môi trường (`.env` / MySQL / Modal endpoint) và sửa lỗi để chạy thông suốt toàn bộ luồng: **Flutter → Backend → AI Service**.
3. Sau khi hệ thống chạy ổn định: cân nhắc **viết lại tầng Backend từ Flask sang Java Spring Boot + MySQL**, giữ nguyên contract REST API JSON để không phá vỡ Flutter App và AI Service.
4. **Quy tắc an toàn:** Tuyệt đối không commit `.env`, API keys, secrets hay file trọng số `.pth`/`.ckpt` lên Git.
