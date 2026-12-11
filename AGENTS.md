# Hướng dẫn & Quy tắc bắt buộc cho AI Agents (`AGENTS.md`)

> Tài liệu này áp dụng cho **mọi AI agent** làm việc trong repository `improve-model-code` (`TSV2026-122`).

---

## 1. Thứ tự đọc bắt buộc

1. Đọc [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) trước tiên để nắm toàn bộ bối cảnh, kết quả đã chạy và điểm nghẽn.
2. Nếu nhiệm vụ liên quan tới đề xuất kiến trúc/loss, sửa code train/eval, chạy Modal hoặc phân tích kết quả: đọc và làm theo [`.agents/skills/rfdetr-arch-research/SKILL.md`](.agents/skills/rfdetr-arch-research/SKILL.md).
3. Chỉ mở file code trong `training/`, `evaluation/`, `configs/` hoặc bài báo trong `papers/` đúng phạm vi nhiệm vụ đang làm; không nạp toàn bộ repo hay đọc PDF lớn nếu bản Markdown đã có đủ công thức.

---

## 2. Quy tắc bắt buộc (Hard Constraints)

### A. Giao thức thí nghiệm & Dữ liệu
- **Khóa cứng protocol**: `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `640×640`, GPU `A100`, `max_epochs=80`, `early_stopping patience=10`, split 70/20/10 (`10.353 / 2.976 / 1.481`), 32 lớp (`1=beef` … `32=tomato`).
- **Không rò rỉ tập Test**: Tuyệt đối không dùng tập Test (`1.481` ảnh) để chọn best epoch, threshold, weight soup, hay tune siêu tham số. Tập Test chỉ được chấm bởi [`evaluation/common_evaluate.py`](evaluation/common_evaluate.py) (`common-coco-v7-640-b1`).
- **Không trộn protocol**: Không bao giờ so sánh trực tiếp số liệu `common-coco-v7-640-b1` với các run `v8 / rfdetr 1.10.1` trong tài liệu tham khảo cũ.

### B. Quy chuẩn kỹ thuật khi viết module cải tiến
- **1 file patch = 1 nguồn sự thật**: Dùng chung cho cả training và evaluation (theo [`patch_template.py`](.agents/skills/rfdetr-arch-research/assets/patch_template.py)) để đồ thị train và inference không bị lệch.
- **Bật/tắt bằng cờ YAML**: Mọi kỹ thuật phải điều khiển qua cờ boolean trong `configs/`, không hard-code hay fallback âm thầm khi thiếu field.
- **Step-0 equivalence**: Nhánh residual mới gắn vào model phải **zero-init** (hoặc scale $\sim 10^{-3}$) để bước 0 tương đương pretrained baseline; với sigmoid gate, dùng `2*sigmoid(z)` hoặc `1 + g*(...)` để khởi đầu tại identity.
- **Loss normalization trap**: RF-DETR chia loss cho tổng số box toàn batch sau `SetCriterion.forward`. Mọi loss dạng mean mới thêm (như InfoNCE/BCE) phải nhân trả `num_boxes` để không bị thu nhỏ.
- **Verify checkpoint loading**: `RFDETRMedium` nạp weights với `strict=False`; phải có kiểm tra strict sau `from_checkpoint()` để fail-fast nếu thiếu key nghiên cứu.

### C. Kỷ luật chi phí GPU & Kiểm định thống kê
- **Không tự ý chạy job Modal dài/tốn phí**: Chỉ chạy unit test cục bộ (`pytest`) hoặc gửi lệnh cho người dùng khi chưa có sự đồng ý rõ ràng cho full run / multi-seed run.
- **Quy tắc kết luận kết quả**:
  - `|ΔmAP50-95| < 0.003` trên 1 seed = **chưa có khác biệt đáng kể** (nhiễu giữa các lần train), cấm tuyên bố cải thiện.
  - Muốn kết luận cải thiện chính thức phải có **≥ 3 seeds** trên cả baseline và nhánh mới + **paired bootstrap 95% CI** không chứa `0`.
- **Trung thực tuyệt đối**: Không bịa công thức, không tự điền số liệu chưa chạy, giữ nguyên [`papers/pdf/`](papers/pdf/), không commit `.env` / secrets / `.pth` / `.ckpt`.

---

## 3. Bộ lệnh chuẩn

```powershell
# 1. Unit test cục bộ
pytest .\tests\test_improve_v1.py

# 2. Chẩn đoán các lớp yếu từ kết quả đã đánh giá (không tốn GPU)
python -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\compare_results.py experiments\v1\scu_only\result_RFDETR_Medium.json --diagnose 8

# 3. Kiểm định Paired Bootstrap 95% CI
python -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\paired_bootstrap.py --gt <test_annotations.json> --baseline <base_preds.json.gz> --candidate <cand_preds.json.gz> --n-boot 2000

# 4. Huấn luyện trên Modal A100
modal run --detach .\training\modal_train.py --mode <baseline|improve|improve_v2> --config-path /workspace/configs/<path>.yaml

# 5. Đánh giá trên Modal
modal run .\evaluation\common_evaluate.py::evaluate_single --model-name RFDETR_Medium --config-path .\evaluation\profiles\<path>.json
```

---

## 4. Chuẩn phản hồi sau mỗi nhiệm vụ

Trả lời ngắn gọn bằng **tiếng Việt** (giữ nguyên tên file/symbol tiếng Anh) gồm:
1. **Phát hiện & Bằng chứng** (file/symbol/con số thực tế đã kiểm tra).
2. **Thay đổi đã thực hiện** và lý do.
3. **Kiểm tra đã chạy & Kết quả** (`PASS` / `FAIL` / `NOT RUN`).
4. **Bước tiếp theo / Ràng buộc còn lại**.
