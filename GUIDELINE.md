# GUIDELINE — Hướng dẫn chạy Training & Evaluation `RF-DETR-M v3` trên Modal (`TSV2026-122`)

Tài liệu này tổng hợp toàn bộ lệnh chuẩn để chạy huấn luyện (`training/modal_train.py`), tự động chấm điểm (`evaluation/common_evaluate.py`), chuyển đổi nhiều tài khoản Modal, tải kết quả và kiểm định thống kê.

> **Lưu ý bảo mật:** Không bao giờ ghi trực tiếp API key (Roboflow/Modal) vào code hay file `.md`. Luôn dùng `modal secret` và giữ `.env` trong `.gitignore`.

---

## 1. Checklist bắt buộc khi chuyển sang tài khoản Modal mới (làm 1 lần / tài khoản)

Mỗi tài khoản Modal có **Volume**, **Secret** và **Deployed Apps** riêng. Khi đổi sang tài khoản Modal mới, thực hiện lần lượt **3 bước** sau tại thư mục gốc repo (`d:\TongKetNghienCuuKhoaHoc\improve-model-code`):

### Bước 1.1 — Đăng nhập / chuyển profile Modal
```powershell
# Tạo profile mới (đặt tên gợi nhớ, ví dụ: acc1, acc2, acc3)
modal token new --profile acc2

# Kích hoạt profile cần dùng
modal profile activate acc2

# Kiểm tra lại chắc chắn đang đứng ở đúng tài khoản/workspace nào
modal profile current
```

### Bước 1.2 — Tạo Secret chứa Roboflow API Key trên tài khoản mới
Dataset `nckhcict2025/completed-project` (version 5, định dạng COCO) sẽ tự động được tải về Volume `rfdetr-storage` tại `/vol/datasets/completed-project-5/coco` ở lần chạy đầu tiên nếu có secret `roboflow-api-key`:
```powershell
modal secret create roboflow-api-key ROBOFLOW_API_KEY=<YOUR_ROBOFLOW_API_KEY>
```
> Nếu `roboflow-api-key` đã tồn tại và cần cập nhật lại, thêm cờ `--force`.

### Bước 1.3 — Deploy Evaluator chuẩn (`common-coco-v7-640-b1`)
Bắt buộc deploy 1 lần trên mỗi tài khoản để cờ `--auto-eval` sau khi train xong có thể gọi hàm `app-common-coco-evaluate / evaluate_models_cloud` (đảm bảo giữ đúng `protocol_id` và phiên bản thư viện chuẩn):
```powershell
modal deploy .\evaluation\common_evaluate.py
```

---

## 2. Kiểm tra nhanh trước khi chạy dài (tùy chọn)

Không bắt buộc nếu code không đổi, nhưng nên dùng khi vừa sửa code hoặc thử cấu hình mới:

```powershell
# 1. Unit test cục bộ (0 tốn GPU, chạy ~4 giây)
C:\Users\trana\AppData\Local\Programs\Python\Python313\python.exe -m pytest tests\test_improve_v3.py -v

# 2. Smoke test trên Modal A100 (~30 giây, dữ liệu giả: kiểm tra SetCriterion, ASPP step-0, checkpoint round-trip)
modal run .\training\modal_train.py --mode improve_v3 --smoke-test-only --config-path /workspace/configs/v3/aspp_d3_6_12_eiou.yaml

# 3. Probe 1 epoch trên Modal A100 (~12 phút, dữ liệu thật, lưu riêng vào *_probe, KHÔNG chạm tập Test)
modal run .\training\modal_train.py --mode improve_v3 --probe --config-path /workspace/configs/v3/aspp_d3_6_12_eiou.yaml
```

---

## 3. Chạy Full Training + Tự động chấm điểm (`--detach --auto-eval`)

Các lệnh dưới đây chạy ở chế độ nền (`--detach`) trên GPU `NVIDIA A100` (`max_epochs=80`, `early_stopping patience=10`, `640×640`, `batch_size=16`).
Sau khi terminal hiện `FunctionCall ID: ...`, bạn có thể **đóng terminal hoặc tắt máy**, mọi thứ tự chạy tiếp trên Modal Cloud.

### 3.1. Bộ 5 cấu hình `v3` (seed mặc định `42`) — xếp theo thứ tự ưu tiên

```powershell
# 1. ASPP d=(6,12,18) — ưu tiên #1 (xác thực lại mức 0.8843 trên chuẩn rfdetr==1.11.2)
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/aspp_d6_12_18.yaml --auto-eval

# 2. ASPP d=(3,6,12) + EIoU — ưu tiên #2 (kết hợp dilation khớp lưới 40x40 + EIoU siết box thủ công)
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/aspp_d3_6_12_eiou.yaml --auto-eval

# 3. EIoU only — ưu tiên #3 (ablation zero-cost, 0 thêm tham số)
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/eiou_only.yaml --auto-eval

# 4. ASPP d=(3,6,12) — ưu tiên #4 (tách riêng ảnh hưởng dilation (3,6,12) so với (6,12,18))
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/aspp_d3_6_12.yaml --auto-eval

# 5. ASPP d=(6,12,18) + EIoU — ưu tiên #5 (hoàn thiện bảng ablation đầy đủ)
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/aspp_d6_12_18_eiou.yaml --auto-eval
```

### 3.2. Chạy thêm Multi-seed (`>= 3` seeds) để đủ điều kiện kết luận bài báo
Khi đã chọn được cấu hình thắng cuộc (ví dụ `aspp_d6_12_18.yaml`), chạy thêm ít nhất 2 seed khác (`123`, `2026`). Cờ `--seed` tự tách thư mục checkpoint (`*_s123`), log và thư mục kết quả eval (`v3_<variant>_s123`):

```powershell
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/aspp_d6_12_18.yaml --seed 123 --auto-eval
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/aspp_d6_12_18.yaml --seed 2026 --auto-eval
```

*(Nếu cần chạy lại baseline nhiều seed trên tài khoản hiện tại để làm paired bootstrap trên cùng seed, dùng `configs/baseline.yaml` với `--mode baseline`).*

---

## 4. Theo dõi trên Modal Dashboard & Tải kết quả về máy

### 4.1. Xem log & điểm số trực tiếp trên Modal Dashboard
1. Mở app **`rfdetr-baseline`** trên Modal Dashboard → chọn run tương ứng:
   - Theo dõi `Val (ema)` từng epoch trong quá trình train.
   - Khi train xong, kéo xuống cuối log tìm dòng:
     `[AUTO-EVAL] Test Results (mAP@50-95=..., mAP@50=..., mAP@75=..., AP_medium=..., AP_large=..., P=..., R=..., F1=..., FPS=...) | Volume output root: /vol/runs/Common_COCO_Evaluation_Results/v3_<variant>`
2. Hoặc mở app **`app-common-coco-evaluate`** để xem log chi tiết quá trình chấm điểm 1.481 ảnh Test.

### 4.2. Tải kết quả từ Modal Volume về thư mục `experiments/v3/`
```powershell
# Kiểm tra danh sách thư mục kết quả đã lưu trên Volume
modal volume ls rfdetr-storage /runs/Common_COCO_Evaluation_Results

# Xem bên trong thư mục của variant vừa chạy (ví dụ v3_aspp_d6_12_18)
modal volume ls rfdetr-storage /runs/Common_COCO_Evaluation_Results/v3_aspp_d6_12_18

# Tải toàn bộ thư mục run-<timestamp> về máy (thay <run-id> bằng tên thư mục con thực tế)
modal volume get rfdetr-storage /runs/Common_COCO_Evaluation_Results/v3_aspp_d6_12_18/<run-id> .\experiments\v3\aspp_d6_12_18
```

### 4.3. Chấm điểm thủ công (chỉ dùng nếu lúc train quên bật `--auto-eval`)
```powershell
modal run .\evaluation\common_evaluate.py::evaluate_single --model-name RFDETR_Medium --config-path .\evaluation\profiles\v3\aspp_d6_12_18.json
```

---

## 5. Phân tích & Kiểm định thống kê cục bộ (0 tốn GPU)

Sau khi tải được `result_RFDETR_Medium.json` và `RFDETR_Medium_coco_predictions.json.gz` vào `experiments\v3\<variant>\`:

```powershell
# 1. Chẩn đoán tổng hợp & 8 lớp yếu nhất
C:\Users\trana\AppData\Local\Programs\Python\Python313\python.exe -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\compare_results.py experiments\v3\aspp_d6_12_18\result_RFDETR_Medium.json --diagnose 8

# 2. Kiểm định Paired Bootstrap 95% CI (2000 lần lấy mẫu lại) so với Baseline (0.8815)
C:\Users\trana\AppData\Local\Programs\Python\Python313\python.exe -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\paired_bootstrap.py --gt <duong_dan_test_annotations.json> --baseline <duong_dan_baseline_preds.json.gz> --candidate experiments\v3\aspp_d6_12_18\RFDETR_Medium_coco_predictions.json.gz --n-boot 2000
```

**Quy tắc kết luận khoa học (`AGENTS.md`):**
- `|ΔmAP@50-95| < 0.003` trên 1 seed = **chưa có khác biệt đáng kể** (nhiễu giữa các lần train), không tuyên bố cải thiện.
- Kết luận cải thiện chính thức yêu cầu **≥ 3 seeds** cho cả baseline và nhánh mới + **Paired Bootstrap 95% CI** không chứa `0`.

---

## 6. Xử lý nhanh các lỗi thường gặp

| Hiện tượng / Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `Modal Secret 'roboflow-api-key' not found` | Tài khoản Modal mới chưa tạo secret | Chạy lại Bước 1.2: `modal secret create roboflow-api-key ROBOFLOW_API_KEY=...` |
| `NotFoundError: Function 'app-common-coco-evaluate/evaluate_models_cloud' not found` | Quên deploy evaluator trên tài khoản hiện tại | Chạy lại Bước 1.3: `modal deploy .\evaluation\common_evaluate.py` |
| Không thấy run trên Modal Dashboard | Đang xem nhầm profile/workspace Modal | Chạy `modal profile current` để kiểm tra đúng tài khoản đang chạy |
| Lỗi `resume=true but no full training checkpoint` | Đổi `resume: true` trong YAML khi chưa có `last.ckpt` | Đặt lại `resume: false` cho lần train mới |
| Nhắc nhở Git | Tuyệt đối không push `.env`, `.pth`, `.ckpt`, `artifacts/` | Kiểm tra `git status` trước khi `git commit` / `git push` |
