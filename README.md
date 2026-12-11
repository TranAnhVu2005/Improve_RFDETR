# RF-DETR cho nhận diện nguyên liệu nấu ăn (`TSV2026-122`)

Nghiên cứu cải tiến mô hình **RF-DETR-Medium** (`rfdetr==1.11.2`) phục vụ bài toán nhận diện nguyên liệu thực phẩm thô từ hình ảnh, làm đầu vào cho hệ thống gợi ý công thức nấu ăn truyền thống khu vực Đồng bằng sông Cửu Long.

---

## Cây thư mục dự án

```text
improve-model-code/
├── AGENTS.md                          # Quy tắc bắt buộc & bộ lệnh chuẩn cho mọi AI agent
├── PROJECT_CONTEXT.md                 # Tóm tắt nhanh toàn bộ dự án, kết quả & điểm nghẽn
├── .agents/
│   ├── rules/                         # Always-on project rules cho Antigravity
│   └── skills/
│       └── rfdetr-arch-research/      # Bộ skill quy trình nghiên cứu, templates & scripts phân tích
├── docs/                              # Hồ sơ đề tài, báo cáo tổng kết & tài liệu chuẩn dự án
│   ├── proposal/                      # Hồ sơ đề tài NCKH SV 2026 (thuyết minh, giải trình, hợp đồng, PDF)
│   ├── report/                        # Báo cáo tổng kết (BaoCaoNCKH.docx)
│   ├── PROJECT_PROTOCOL.md            # Ràng buộc bất biến về dataset, môi trường, hyperparams & eval
│   └── EXPERIMENT_LOG.md              # Bảng tổng hợp toàn bộ kết quả Baseline và 17 run v1/v2
├── papers/                            # Các bài báo khoa học tham khảo (Markdown)
│   ├── 01_core_detr/                  # Nền tảng RF-DETR gốc và tổng quan họ DETR
│   ├── 02_implemented_methods/        # Bài báo của các kỹ thuật đã triển khai ở v1 & v2
│   ├── 03_reference_or_rejected/      # Bài báo tham khảo thêm hoặc đã loại (EIoU, RFO, HNM, MRI)
│   └── INDEX.md                       # Bản đồ tra cứu paper → kỹ thuật → giới hạn chuyển giao
├── configs/                           # Cấu hình huấn luyện YAML (18 file)
│   ├── baseline.yaml                  # Cấu hình RF-DETR-Medium baseline
│   ├── v1/                            # Cấu hình nhánh v1 (all6, dqcd_only, qar_only, iqcm_only, hifrm_only, scu_only, lue_only)
│   ├── v2/                            # Cấu hình nhánh v2 (all5 và 9 tổ hợp ablation AFPN/ASPP/EGM/MFA/DQCD)
│   └── v3/                            # Cấu hình nhánh v3 (Lightweight ASPP + EIoU: 5 cấu hình ablation)
├── training/                          # Mã nguồn huấn luyện trên Modal A100
│   ├── modal_train.py                 # Entrypoint chạy job GPU trên Modal (--mode baseline | improve | improve_v2 | improve_v3)
│   ├── rfdetr_v3_patch.py             # Patch dùng chung train & eval cho nhánh v3 (Post-Projector ASPP + EIoU)
│   ├── train_baseline.py              # Script huấn luyện RF-DETR-Medium baseline
│   ├── train_improve_v1.py            # Script huấn luyện nhánh cải tiến v1 (QAR, DQCD, IQCM, HIFRM, SCU, LUE)
│   ├── train_improve_v2.py            # Script huấn luyện nhánh cải tiến v2 (DQCD, AFPN, ASPP, EGM, MFA)
│   ├── train_improve_v3.py            # Script huấn luyện nhánh cải tiến v3 (ASPP + EIoU)
│   └── epoch_logger.py                # Ghi và đồng bộ log loss/metrics từng epoch
├── evaluation/                        # Đánh giá chuẩn COCO trên tập Test
│   ├── common_evaluate.py             # Script đánh giá COCO chính thức (common-coco-v7-640-b1)
│   ├── rfdetr_custom_inference.py     # Adapter khôi phục QAR/IQCM cho nhánh v1 lúc inference
│   ├── rfdetr_v2_inference.py         # Adapter khôi phục AFPN/ASPP/EGM/MFA cho nhánh v2 lúc inference
│   ├── models_config.json             # Cấu hình benchmark mặc định dùng chung
│   ├── profiles/                      # Profile đánh giá JSON tách riêng cho từng ablation
│   │   ├── v1/                        # 6 profile v1 (dqcd_only, qar_only, iqcm_only, hifrm_only, scu_only, lue_only)
│   │   ├── v2/                        # 10 profile v2 (all5, aspp_egm_mfa, afpn_aspp, ...)
│   │   └── v3/                        # 5 profile v3 (aspp_d6_12_18, aspp_d3_6_12, eiou_only, ...)
│   └── README.md                      # Hướng dẫn vận hành đánh giá trên Modal / Local
├── experiments/                       # Lưu trữ kết quả đánh giá đã hoàn tất (tách khỏi code)
│   ├── v1/                            # 7 thư mục kết quả nhánh v1
│   └── v2/                            # 10 thư mục kết quả nhánh v2
├── scripts/                           # Script tiện ích ngoài vòng lặp train/eval
│   └── download_dataset.py            # Tải dataset COCO từ Roboflow về máy local
├── tests/                             # Kiểm thử tự động (pytest)
│   └── test_improve_v1.py             # Unit test kiểm tra config, loss weights và merge logic của v1
├── artifacts/                         # Lưu trữ checkpoint nặng cục bộ (git-ignored)
│   └── checkpoints/                   # best.pth, checkpoint_29.ckpt, last.ckpt
└── README.md                          # Tài liệu tổng quan dự án (file này)
```

---

## Vai trò từng phần chính

- **`docs/` & `papers/`**: Toàn bộ phần hành chính, thuyết minh, báo cáo NCKH, tài liệu bài báo gốc và nhật ký kết quả thực nghiệm (`EXPERIMENT_LOG.md`). Tách biệt hoàn toàn khỏi mã nguồn để dễ tra cứu và viết báo cáo.
- **`configs/` & `training/`**: Chứa toàn bộ phần huấn luyện mô hình. Mỗi thực nghiệm chỉ cần 1 file `.yaml` trong `configs/v1/` hoặc `configs/v2/` truyền vào `training/modal_train.py`.
- **`evaluation/` & `experiments/`**: `evaluation/` chỉ chứa code đánh giá (`common_evaluate.py`) và cấu hình đầu vào (`profiles/`), còn toàn bộ kết quả đầu ra (JSON, CSV per-class, predictions `.json.gz`, biểu đồ) được lưu gọn theo tên chuẩn trong `experiments/v1/` và `experiments/v2/`.
- **`scripts/`, `tests/`, `artifacts/`**: Dọn sạch các script rời và file checkpoint nặng (`.pth`, `.ckpt`) ra khỏi thư mục gốc; `artifacts/` được bỏ qua trong `.gitignore` để không làm lỗi khi push lên GitHub.
- **`.agents/skills/rfdetr-arch-research/`**: Đóng vai trò khung quy trình nghiên cứu chuẩn (chẩn đoán lớp yếu bằng `compare_results.py`, kiểm định bootstrap 95% CI bằng `paired_bootstrap.py`, quy tắc multi-seed và chuẩn viết patch mới).

---

## Protocol cố định

- **Dataset**: Roboflow `nckhcict2025/completed-project/v5`, 32 lớp (`1=beef` .. `32=tomato`), **14.810 ảnh / 38.010 BBox** chia **70/20/10** (`10.353 Train / 2.976 Val / 1.481 Test`).
- **Môi trường & Siêu tham số**: `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `640×640`, GPU `NVIDIA A100` (Modal), `epochs=80`, `early_stopping patience=10`, `seed=42`, `batch_size=16`.
- **Đánh giá**: `common-coco-v7-640-b1` trên tập Test 1.481 ảnh qua `evaluation/common_evaluate.py`. Chi tiết quy tắc xem tại [`docs/PROJECT_PROTOCOL.md`](docs/PROJECT_PROTOCOL.md).

---

## Hướng dẫn chạy nhanh

### 1. Huấn luyện trên Modal

```powershell
# Baseline
modal run --detach .\training\modal_train.py --mode baseline --config-path /workspace/configs/baseline.yaml

# Nhánh cải tiến v1 (ví dụ scu_only.yaml, dqcd_only.yaml, ...)
modal run --detach .\training\modal_train.py --mode improve --config-path /workspace/configs/v1/<ten_config>.yaml

# Nhánh cải tiến v2 (ví dụ aspp_egm_mfa.yaml, all5.yaml, ...)
modal run --detach .\training\modal_train.py --mode improve_v2 --config-path /workspace/configs/v2/<ten_config>.yaml

# Nhánh cải tiến v3 (ví dụ aspp_d3_6_12.yaml, eiou_only.yaml, aspp_d3_6_12_eiou.yaml)
modal run --detach .\training\modal_train.py --mode improve_v3 --config-path /workspace/configs/v3/<ten_config>.yaml
```

> Lưu ý: `--detach` giúp job tiếp tục chạy trên Modal sau khi đóng terminal; kiểm tra `FunctionCall ID` và log trên Modal Dashboard. Các thí nghiệm mới cần đặt `resume: false` và thư mục `outputs` riêng trong YAML.

### 2. Đánh giá & Phân tích kết quả

```powershell
# Đánh giá checkpoint trên tập Test với profile tương ứng
modal run .\evaluation\common_evaluate.py::evaluate_single --model-name RFDETR_Medium --config-path .\evaluation\profiles\v1\scu_only.json

# Chẩn đoán các lớp yếu từ kết quả đã đánh giá
python -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\compare_results.py experiments\v1\scu_only\result_RFDETR_Medium.json --diagnose 8

# Kiểm định Paired Bootstrap 95% CI giữa baseline và mô hình mới
python -X utf8 .\.agents\skills\rfdetr-arch-research\scripts\paired_bootstrap.py --gt <test_annotations.json> --baseline <baseline_preds.json.gz> --candidate <candidate_preds.json.gz> --n-boot 2000
```

### 3. Tải dữ liệu & Chạy Unit Test cục bộ

```powershell
# Tải dataset về máy (cần ROBOFLOW_API_KEY)
python .\scripts\download_dataset.py

# Chạy kiểm thử unit test
pytest .\tests\test_improve_v1.py
```

Xem chi tiết bảng tổng hợp 17 thực nghiệm và chẩn đoán điểm nghẽn hiện tại tại [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
