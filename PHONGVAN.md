# CẨM NANG PHỎNG VẤN JAIST — ĐỒ ÁN #3: NGHIÊN CỨU KHOA HỌC `RF-DETR` (`TSV2026-122`)

> **Mục tiêu tài liệu:** Giúp bạn nắm chắc 100% mọi công nghệ, con số, quy trình nghiên cứu và câu hỏi phản biện cho buổi phỏng vấn tiếng Anh với **Giáo sư Kazuhiro Ogata (JAIST)**. Mỗi mục đều viết bằng **tiếng Việt dễ hiểu**, kèm từ khóa tiếng Anh chuyên ngành trong ngoặc để bạn dễ chuyển sang trả lời tiếng Anh.

---

## Phần 1 — Tóm tắt đồ án trong 30 giây (Elevator Pitch)

- **Tên đề tài:** Nhận diện nguyên liệu nấu ăn Việt Nam bằng hình ảnh sử dụng mô hình Object Detection thế hệ mới **RF-DETR**, phục vụ hệ thống gợi ý món ăn truyền thống vùng Đồng bằng sông Cửu Long (*Image-based recipe recommendation for traditional dishes in the Mekong Delta region*).
- **Bài toán cốt lõi:** Từ ảnh chụp nguyên liệu thực phẩm thô (tôm, thịt bò, thịt gà, đậu bắp, cà chua, hành lá…), mô hình phải **khoanh vùng chính xác vị trí (bounding box)** và **phân loại đúng tên nguyên liệu** trong **32 lớp**.
- **Đóng góp của tôi trong dự án:**
  1. Xây dựng bộ đánh giá chuẩn hóa (`common-coco-v7-640-b1`) để so sánh công bằng **8 mô hình Object Detection** trên cùng tập **14.810 ảnh**.
  2. Chẩn đoán điểm nghẽn độ chính xác của mô hình dẫn đầu (**RF-DETR-Medium**), thử nghiệm hơn **20 biến thể cải tiến kiến trúc & hàm loss** (ASPP, EIoU, D-FINE FDR, GFLv2 DGQP/QAR, EMA Greedy Weight Soup).
  3. Tự động hóa toàn bộ quy trình train và chấm điểm trên **GPU đám mây Modal (NVIDIA A100)**, đảm bảo tái lập thí nghiệm và không rò rỉ dữ liệu Test.

---

## Phần 2 — Bài toán & Tập dữ liệu (Dataset)

- **Nguồn & công cụ quản lý:** Dữ liệu tự thu thập và gán nhãn thủ công trên **Roboflow** (`nckhcict2025/completed-project`, version 5, định dạng chuẩn **COCO**).
- **Quy mô:** **14.810 ảnh** kích thước chuẩn hóa **640×640**, tổng cộng **38.010 bounding boxes**, **32 lớp nguyên liệu** (`beef`, `bellpepper`, `chicken`, `okra`, `shrimp`, `tomato`…).
- **Tỷ lệ chia dữ liệu (70 / 20 / 10):**
  - **Train:** `10.353 ảnh` (dùng để học trọng số mô hình).
  - **Validation (Val):** `2.976 ảnh` (dùng để theo dõi early stopping, chọn epoch tốt nhất, chọn tham số hậu xử lý).
  - **Test:** `1.481 ảnh` (**khóa cứng**, chỉ dùng 1 lần duy nhất lúc chấm điểm cuối cùng để tránh gian lận/rò rỉ dữ liệu — *no test leakage*).
- **Đặc thù thực tế của ảnh (rất hay được hỏi):**
  - Có ảnh chụp gần, ảnh chụp xa, nhiều nguyên liệu nằm chồng/cạnh nhau.
  - Không có vật thể siêu nhỏ `< 32×32 px` (`AP_small = -1.0`), chủ yếu là vật thể cỡ vừa (`medium`) và cỡ lớn (`large`).
  - Bounding box được vẽ thủ công nên biên hộp đôi khi hơi rộng/lệch nhẹ vài pixel — đây là lý do chính khiến `mAP@50` rất cao (~`0.987`) nhưng `mAP@50-95` khó tăng ở ngưỡng IoU khắt khe (`0.75–0.95`).

---

## Phần 3 — Giải thích toàn bộ công nghệ đã ghi trong CV

| Công nghệ trong CV | Nó là gì? | Tôi dùng để làm gì trong dự án này? |
|---|---|---|
| **Python** | Ngôn ngữ lập trình chính cho AI/ML. | Viết toàn bộ code huấn luyện, vá kiến trúc (patch), đánh giá COCO, phân tích lỗi và unit test. |
| **PyTorch** | Framework Deep Learning phổ biến nhất. | Cài đặt các module mạng nơ-ron mới (`FDREdgeHead`, `DGQPQualityHead`, `LightweightASPP`), hàm loss (`EIoU`, `FGL`), tính gradient và gộp trọng số model. |
| **RF-DETR (DINOv2)** | Mô hình phát hiện vật thể thời gian thực dựa trên Transformer (*Roboflow DETR*), dùng backbone **DINOv2** (Vision Transformer tiền huấn luyện mạnh mẽ). | Là **mô hình chính** đạt độ chính xác cao nhất trong 8 mô hình. Khác YOLO ở chỗ không cần bước hậu xử lý NMS (*Non-Maximum Suppression*) mà dùng **Hungarian Matching** ghép cặp trực tiếp. |
| **YOLO (YOLO26x, YOLOv11) & RT-DETR-L** | Các mô hình Object Detection phổ biến (họ CNN 1-stage và Transformer của Ultralytics). | Dùng làm **đối thủ so sánh (baselines)** trong bảng benchmark 8 mô hình để chứng minh RF-DETR-Medium vượt trội cả về độ chính xác lẫn hiệu năng. |
| **Torchvision** | Thư viện thị giác máy tính của PyTorch. | Cung cấp các mô hình baseline cổ điển hơn (`Faster R-CNN`, `FCOS`, `RetinaNet`) để hoàn thiện bảng so sánh 8 mô hình. |
| **Modal (NVIDIA A100)** | Nền tảng chạy GPU trên đám mây (*Serverless Cloud GPU*). | Chạy huấn luyện nền (`--detach`) trên GPU **A100 40GB/80GB** với ảnh 640×640, tự động lưu checkpoint (`best.pth`, `last.ckpt`) lên **Modal Volume** (`rfdetr-storage`) chống mất dữ liệu khi hết giờ. |
| **Roboflow** | Nền tảng gán nhãn và quản lý dataset thị giác máy tính. | Lưu trữ, chia tập 70/20/10 và tự động tải bộ 14.810 ảnh chuẩn COCO về Modal khi bắt đầu train. |
| **PyCOCOtools (`COCOeval`)** | Thư viện chuẩn quốc tế tính điểm Object Detection. | Chấm điểm công bằng tuyệt đối cho cả 8 mô hình và các phiên bản cải tiến theo cùng 1 giao thức (`common-coco-v7-640-b1`). |
| **YAML & JSON Profiles** | Định dạng file cấu hình tách biệt với code. | Bật/tắt từng kỹ thuật cải tiến (`aspp`, `eiou`, `fdr`, `dgqp_qar`, `ema_soup`) bằng cờ `true/false` mà không sửa code cứng. |
| **Pytest** | Công cụ viết kiểm thử tự động (*Unit Testing*). | Kiểm tra logic trước khi đẩy lên GPU đắt tiền: kiểm tra đầu ra ở bước 0 giống hệt baseline, kiểm tra gradient khác `NaN`, kiểm tra nạp lại checkpoint không sót weight. |

---

## Phần 4 — Giải thích các chỉ số đánh giá (Metrics) bằng ngôn ngữ đơn giản

- **IoU (*Intersection over Union*):** Tỷ lệ phần giao chia phần hợp giữa **khung mô hình đoán** và **khung nhãn thật**. `IoU = 1.0` là trùng khít 100%; `IoU >= 0.5` là đoán trúng vị trí tương đối.
- **Precision (Độ chính xác dương):** Trong 100 khung mô hình báo là "cà chua", có bao nhiêu khung thực sự đúng? (`Precision` cao = ít báo nhầm/dư khung).
- **Recall (Độ phủ):** Trong 100 quả cà chua thật có trong ảnh, mô hình tìm ra được bao nhiêu quả? (`Recall` cao = ít bỏ sót).
- **F1-score:** Trung bình điều hòa giữa Precision và Recall (đo tại ngưỡng tin cậy `conf = 0.55`).
- **mAP@50:** Độ chính xác trung bình khi chỉ yêu cầu khung đoán trùng nhãn thật `IoU >= 0.50` (khá dễ → mô hình của mình đạt **0.9866–0.9880**, tức ~98.7%).
- **mAP@50-95 (Chỉ số quan trọng nhất):** Lấy trung bình mAP qua **10 ngưỡng IoU từ 0.50 đến 0.95** (bước 0.05). Muốn chỉ số này cao, mô hình vừa phải **đoán đúng tên** vừa phải **vẽ khung thật sát** ở ngưỡng `0.75–0.95`.
- **AP_medium / AP_large:** `mAP@50-95` tính riêng cho vật thể cỡ vừa (`32²–96² px`) và cỡ lớn (`> 96² px`).
- **Parameters (M) & GFLOPs:** Kích thước mô hình (triệu tham số) và lượng phép tính cần cho 1 ảnh (tỷ phép tính). Càng nhỏ càng nhẹ.
- **Latency (ms/img) & FPS:** Thời gian xử lý 1 ảnh (mili-giây) và số khung hình xử lý được trong 1 giây. Latency thấp / FPS cao = chạy nhanh.

---

## Phần 5 — Quy trình nghiên cứu & Câu chuyện kết quả (Ablation Study)

### 5.1. Benchmark 8 mô hình (Chứng minh RF-DETR-Medium là tốt nhất)
Chạy cùng giao thức `common-coco-v7-640-b1` (`640×640`, batch size 1 khi đo tốc độ, early stopping `patience=10`, tối đa `80 epochs`):

- **#1 RF-DETR-Medium (`rfdetr==1.11.2`):** **`0.8783` mAP@50-95** (`0.9866` mAP@50, `39.09` GFLOPs, `33.60M` params, `48.40` FPS). *(Ở phiên bản `rfdetr` cũ hơn dùng Albumentations đạt `0.8815`)*.
- **#2 RT-DETR-L:** `0.8738` mAP@50-95 (`54.06` GFLOPs, `18.74` FPS).
- **#3 YOLO26x:** `0.8733` mAP@50-95 (`104.46` GFLOPs, `58.88M` params, `47.54` FPS).
- **#4 YOLOv11:** `0.8601` mAP@50-95 (rất nhẹ `3.24` GFLOPs, `78.71` FPS nhưng kém chính xác hơn).
- **#5–#8 (`FCOS`, `Faster R-CNN ResNet50`, `RetinaNet`, `Faster R-CNN MobileNetV3`):** từ `0.7955` đến `0.8238`.

→ **Kết luận bước 1:** Chọn **RF-DETR-Medium** làm Baseline vì đứng #1 độ chính xác, nhẹ hơn YOLO26x gần **2.7× GFLOPs** và nhanh hơn RT-DETR-L **2.6× FPS**.

### 5.2. Chẩn đoán điểm nghẽn trước khi cải tiến
- `mAP@50 = 0.9866` chứng tỏ mô hình **hầu như không bỏ sót vật thể**.
- Phần điểm bị mất nằm ở **độ sát của khung tại IoU cao (`0.75–0.95`)** và các **vật thể cỡ vừa (`AP_medium = 0.7745`)**, tập trung ở các lớp hình dáng đa dạng như `chicken (0.7288)`, `okra (0.7345)`, `chickenleg (0.7993)`.

### 5.3. Các thử nghiệm cải tiến (Ablation) & Bài học rút ra
*(Tất cả đều so công bằng trên cùng `rfdetr==1.11.2` với Baseline **`0.8783`**)*:

1. **Nhánh `v3` — Thử `ASPP` (trích xuất đa tỷ lệ sau backbone) và `EIoU` (thay hàm loss hộp):**
   - `v3/aspp_d6_12_18`: `0.8769` (`-0.0014`)
   - `v3/eiou_only`: `0.8754` (`-0.0029`)
   - `v3/aspp_d6_12_18_eiou`: `0.8736` (`-0.0047`)
   - **Bài học (rất giá trị khi trả lời giáo sư):**
     - **Tại sao ASPP không tăng?** Vì DINOv2 là Vision Transformer đã có *global self-attention* và RF-DETR-M chỉ xuất 1 mức đặc trưng `P4 (40×40)`, nên chèn thêm tích chập giãn nở làm nhiễu nhẹ đặc trưng tiền huấn luyện.
     - **Tại sao EIoU giảm?** Do chỉ thay EIoU ở bước tính loss hồi quy mà **Hungarian Matcher vẫn ghép cặp bằng GIoU** (lệch mục tiêu giữa ghép cặp và tối ưu), cộng với nhãn vẽ tay có sai số nhỏ nên bị EIoU phạt gắt phần `(w, h)`.
   - **Phát hiện quan trọng về môi trường:** Phát hiện thư viện `rfdetr==1.11.2` đổi backend resize ảnh lúc train từ Albumentations sang `torchvision`, làm Baseline dịch từ `0.8815 → 0.8783` (`-0.0032`). Ta đã **train lại Baseline trên đúng `rfdetr==1.11.2`** để đảm bảo so sánh công bằng 100%, không trộn số liệu khác phiên bản.

2. **Nhánh `v4 / v4.1` — Đánh thẳng vào định vị hộp & gộp trọng số:**
   - **Kỹ thuật 1 — EMA Greedy Weight Soup (*Model Soups, ICML 2022*):** Lưu top-5 checkpoint tốt nhất theo tập **Val**, rồi thử lấy trung bình cộng trọng số lần lượt — chỉ giữ checkpoint nào làm `Val mAP` tăng.
     - **Kết quả (`v4/native_soup`):** **`0.8806` (`+0.0023` so với Baseline `0.8783`)**, `mAP@50 = 0.9880`, `mAP@75 = 0.9581`, **0 thêm tham số, 0 thêm FLOPs**.
   - **Kỹ thuật 2 — D-FINE FDR/FGL (*ICLR 2025*) + GFLv2 DGQP/QAR (*CVPR 2021*):**
     - `FDREdgeHead`: Học phân phối xác suất cho 4 cạnh hộp (khởi tạo bằng `0` ở bước 0 để giữ nguyên baseline ban đầu) giúp tinh chỉnh viền hộp sắc nét hơn.
     - `DGQPQualityHead` + `QAR`: Dự đoán chất lượng IoU của từng khung rồi trộn điểm `score = cls^(1-β) · quality^β` (`β` chọn trên tập **Val**).
     - **Gỡ lỗi thực tế (`v4` → `v4.1`):** Lần chạy `v4` đầu tiên bị sập `Recall` (`0.9496`, `mAP 0.8659`) vì gradient của `DGQP` truyền ngược làm nhiễu nhánh phân loại `class_embed`. Khi sửa thành **`v4.1`** (`detach()` đầu vào `DGQP` và giảm `fgl_weight` từ `0.25 → 0.05`) kết hợp Soup:
       - **`v4.1/full_soup` đạt `0.8800` (`+0.0017`)**, đặc biệt **`Recall` tăng cao nhất toàn dự án (`0.9803`)** và **`AP_medium` tăng lên `0.7802` (`+0.0057`)**, giữ tốc độ `47.45 FPS`.
       - Giải thích được tại sao `Precision@0.55` giảm từ `0.9801 → 0.9636`: do phép nhân trọng số `QAR` nâng điểm confidence một số hộp có quality cao vượt ngưỡng cố định `0.55`, đánh đổi `Precision` lấy `Recall` ở ngưỡng này trong khi `mAP@50-95` (quét mọi ngưỡng) vẫn tăng.

### 5.4. Kỷ luật khoa học (Điểm cộng rất lớn với giáo sư Nhật)
- **Không gian lận tập Test (*Zero Test Leakage*):** Mọi quyết định (early stopping, chọn epoch, gộp Greedy Soup, sweep hệ số `β`) đều thực hiện 100% trên tập **Val**.
- **Trung thực thống kê (*Statistical Rigor*):** Với chênh lệch `< 0.003` trên **1 seed (`seed=42`)**, tôi **chưa vội kết luận** là cải thiện chắc chắn; hướng tiếp theo là chạy đủ **≥ 3 seeds** và kiểm định **Paired Bootstrap 95% CI** xem khoảng tin cậy có loại trừ `0` hay không.

---

## Phần 6 — Bộ 12 câu hỏi phỏng vấn giáo sư JAIST hay hỏi & Cách trả lời

### Nhóm 1: Kiến thức nền & Thiết kế hệ thống
1. **Tại sao bạn chọn RF-DETR-Medium thay vì YOLO (YOLOv11 / YOLO26x)?**
   - *Cách trả lời:* Tôi đã benchmark công bằng cả 8 mô hình trên cùng tập 1.481 ảnh test. RF-DETR-Medium đạt `mAP@50-95` cao nhất (`0.8783` / `0.8815`), cao hơn YOLO26x (`0.8733`), trong khi dùng ít hơn gần 2.7 lần phép tính (`39.09` vs `104.46 GFLOPs`), ít tham số hơn (`33.60M` vs `58.88M`) và không cần NMS.
2. **RF-DETR khác gì với DETR truyền thống và dùng backbone gì?**
   - *Cách trả lời:* RF-DETR dùng backbone **DINOv2** (Vision Transformer tự giám sát mạnh), đưa ra 1 mức đặc trưng `P4` (stride 16, `40×40` ở ảnh `640×640`), kết hợp **Group DETR** lúc train để hội tụ nhanh và decoder nhẹ 4 lớp nên chạy được thời gian thực (~`48 FPS` trên A100).
3. **Bạn hiểu `mAP@50` và `mAP@50-95` khác nhau thế nào? Tại sao `mAP@50` cao mà `mAP@50-95` thấp hơn?**
   - *Cách trả lời:* `mAP@50` chỉ cần IoU ≥ 0.50 (tìm đúng vật thể là được), còn `mAP@50-95` đòi hỏi hộp đoán phải khớp rất sát tới IoU 0.95. Bộ dữ liệu của chúng tôi `mAP@50` đã gần bão hòa (`~0.987`), nên điểm mất đi nằm ở sai số viền hộp vài pixel và một phần do bounding box vẽ thủ công hơi lỏng.

### Nhóm 2: Kỹ thuật cải tiến & Xử lý sự cố (Ablation Study)
4. **Tại sao các cải tiến `ASPP` và `EIoU` của bạn lại không vượt được Baseline?**
   - *Cách trả lời:* Với `ASPP`, DINOv2 đã có global self-attention nên conv giãn nở thêm không mang lại thông tin mới trên bản đồ `40×40`. Với `EIoU`, việc chỉ đổi box regression loss mà giữ nguyên GIoU trong Hungarian Matcher gây lệch mục tiêu ghép cặp, đồng thời EIoU phạt mạnh sai số `(w, h)` trên nhãn vẽ tay.
5. **Kỹ thuật `EMA Greedy Weight Soup` hoạt động thế nào? Tại sao các checkpoint của cùng 1 lần train lại gộp được?**
   - *Cách trả lời:* Ở các epoch cuối gần hội tụ, mô hình dao động xung quanh cùng một vùng cực tiểu phẳng (*loss basin*). Lấy trung bình trọng số top các epoch tốt nhất trên tập **Val** giúp triệt tiêu nhiễu ngẫu nhiên từng epoch, làm mượt biên hộp. Nhờ chỉ giữ checkpoint nào làm tăng `Val mAP`, `native_soup` tăng lên `0.8806` mà **không tăng thêm 1 tham số hay FLOPs nào**.
6. **`FDREdgeHead` (D-FINE) và `DGQP/QAR` (GFLv2) làm nhiệm vụ gì?**
   - *Cách trả lời:* `FDR` thay vì đoán thẳng 4 tọa độ, học phân phối xác suất cho 4 cạnh hộp (khởi tạo 0 ở bước 0) để tinh chỉnh viền hộp ở IoU cao — thực tế giúp `AP_medium` tăng lên `0.7802`. `DGQP` dự đoán độ khít IoU từ phân phối cạnh, rồi `QAR` kết hợp với điểm phân loại để xếp hạng hộp khít lên trên.
7. **Bạn đã phát hiện và sửa lỗi gì khi chuyển từ `v4` sang `v4.1`?**
   - *Cách trả lời:* Ở `v4`, gradient từ nhánh dự đoán chất lượng `DGQP` truyền ngược vào decoder làm nhiễu nhánh phân loại (`Recall` sập xuống `0.9496`). Sang `v4.1`, tôi thêm `.detach()` trước `DGQP` và hạ `fgl_weight` từ `0.25` xuống `0.05`; kết quả `Recall` hồi phục lên `0.9803` và `mAP@50-95` tăng từ `0.8659` lên `0.8800`.
8. **Tại sao phải khởi tạo 0 (*zero-initialization*) cho nhánh residual mới?**
   - *Cách trả lời:* Vì ta đang fine-tune từ trọng số pretrained rất mạnh của RF-DETR/DINOv2. Nếu khởi tạo ngẫu nhiên ngay từ bước 0, đầu ra bị nhiễu sẽ phá hỏng đặc trưng pretrained và làm mô hình tụt điểm ngay đầu quá trình train.

### Nhóm 3: Quy trình khoa học & Câu hỏi của giáo sư nghiên cứu (Rất quan trọng tại JAIST)
9. **Làm sao bạn đảm bảo không bị rò rỉ tập Test (*test leakage*) và công bằng khi so sánh?**
   - *Cách trả lời:* Mọi bước chọn epoch, chọn `EMA Soup` hay tham số `qar_beta` đều chạy hoàn toàn trên tập **Val (`2.976` ảnh)**. Tập **Test (`1.481` ảnh)** được khóa cứng, chỉ chấm bởi 1 script chuẩn `common_evaluate.py` với SHA-256 kiểm tra toàn vẹn dữ liệu. Khi phát hiện `rfdetr==1.11.2` đổi backend augmentation làm Baseline dịch từ `0.8815 → 0.8783`, tôi đã train lại Baseline trên đúng `1.11.2` để so sánh cùng môi trường.
10. **Tại sao bạn có dùng `Pytest` và `smoke test` trong một dự án AI?**
    - *Cách trả lời:* Train 1 lần trên A100 tốn 5–8 giờ GPU. Tôi viết `pytest` kiểm tra cục bộ (shape, zero-init, gradient, config YAML/JSON) và chạy `smoke test` (~30 giây GPU) để bắt lỗi trước khi chạy dài — giống như lần phát hiện lỗi `score_threshold` hay lỗi kẹp biên step-0 (`0.0624`) nhờ test tự động.
11. **Với mức tăng `+0.0023` (`0.8783 → 0.8806`), bạn có kết luận phương pháp của bạn chắc chắn tốt hơn chưa?**
    - *Cách trả lời (rất ghi điểm về sự trung thực khoa học):* **Chưa đủ để kết luận chính thức**, vì con số này mới trên **1 seed (`42`)** và mức chênh `< 0.003` vẫn có thể chịu ảnh hưởng của run-to-run variance. Để khẳng định chắc chắn cho bài báo, bước tiếp theo phải chạy tối thiểu **3 seeds** cho cả Baseline và phương pháp đề xuất, rồi chạy kiểm định **Paired Bootstrap 95% CI**.
12. **Tại sao bạn muốn sang JAIST nghiên cứu cùng giáo sư Kazuhiro Ogata?**
    - *Gợi ý hướng trả lời:* Giáo sư Ogata rất mạnh về **Formal Methods / Verification (Kiểm chứng hình thức & độ tin cậy phần mềm/hệ thống)**. Bạn có thể liên kết tự nhiên với thói quen bạn đang làm trong dự án: bạn không chỉ chạy mô hình theo cảm tính, mà luôn đặt **tính đúng đắn, kiểm chứng tự động (unit test, invariants như step-0 equivalence, provenance hashing, kiểm định thống kê)** lên hàng đầu — và bạn muốn học thêm tư duy kiểm chứng chặt chẽ, bài bản từ lab của thầy để áp dụng cho các hệ thống AI đáng tin cậy (*Reliable AI Systems*).

---

## Phần 7 — Checklist chuẩn bị trước ngày phỏng vấn (15–17/12/2026)

- [ ] **BẮT BUỘC:** Điền form xác nhận tham dự **trước `00:00` ngày `14/12/2026`**.
- [ ] In sẵn **01 bản CV tiếng Anh** + **Bảng điểm tích lũy** + bản sao chứng chỉ ngoại ngữ (nếu có).
- [ ] Có mặt trước giờ hẹn ít nhất **15 phút** tại Phòng họp 1 (Văn phòng Ban Giám hiệu).
- [ ] Đọc kỹ lại cả **Đồ án #1 (Library Management System)** và **Đồ án #2 (TOEIC E-learning)** trong CV: nắm chắc kiến trúc, luồng JWT/OAuth, PayOS webhook, và cách tích hợp Gemini AI.
- [ ] **Nguyên tắc vàng khi trả lời giáo sư Nhật:** Nếu gặp câu hỏi chuyên sâu chưa rõ, **không đoán bừa** — hãy nói thẳng điểm mình đã kiểm chứng, điểm nào chưa thử, và hướng bạn sẽ kiểm tra như thế nào.
