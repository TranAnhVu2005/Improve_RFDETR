# JAIST Interview Guide (English) — Project #3: Ingredient Detection & Recipe Recommender

This guide is tailored strictly to what is written on your CV:
- **Role:** Project Leader / Scientific Research Student Researcher (`05/2026 – NOW`)
- **Tech:** `Python, PyTorch, RF-DETR, YOLO, Torchvision, Modal (GPU), Roboflow`
- **Core Scope:** 8-model benchmark on 14,810 images (32 classes), automated Modal cloud GPU training & standardized COCO evaluation, and **EMA Greedy Weight Soup** as the current improvement direction.

---

## 1. Project Introduction (Ready to Speak Aloud)

### 30-Second Version (Short & Clear)
> "In my student scientific research project, I lead the computer vision part of an image-based recipe recommendation system for traditional Mekong Delta dishes. Our goal is to detect 32 types of raw cooking ingredients from photos. I built a standardized benchmark across 8 deep learning models—including RF-DETR, RT-DETR, YOLO, and Faster R-CNN—on 14,810 images. RF-DETR-Medium achieved the highest accuracy with 0.8815 mAP@50-95 and 0.9863 mAP@50. I also automated our training and COCO evaluation pipeline on Modal A100 cloud GPUs so all experiments are reproducible, checkpoints are saved automatically, and results are directly comparable."

### 60-Second Version (If the Professor Wants More Detail)
> "Our project builds an ingredient detection model for Vietnamese cooking recipes in the Mekong Delta. We collected and manually annotated 14,810 images across 32 ingredient classes using Roboflow, split 70/20/10 into training, validation, and test sets.
>
> As project leader for the model evaluation and improvement pipeline, I wanted to make sure all 8 candidate models were compared fairly. So I set up a unified COCO evaluation pipeline at 640×640 resolution and batch size 1 on Modal A100 GPUs. Among all 8 models, RF-DETR-Medium stood out with the best accuracy—0.8815 mAP@50-95 in our initial benchmark, and 0.8783 when re-evaluated under the pinned `rfdetr 1.11.2` environment—while remaining lightweight at 39.09 GFLOPs and 33.60 million parameters.
>
> Currently, to further improve accuracy without adding any inference cost, I am applying EMA Greedy Weight Soup, which averages the best validation checkpoints from the same training run and has improved mAP@50-95 from 0.8783 to 0.8806 on our first seed, with multi-seed validation planned next."

---

## 2. Quick 1-Sentence Answers for Each Technology on Your CV

| Tech on CV | How to explain it simply in English |
|---|---|
| **Python** | "Python is the main language I used to write the training scripts, evaluation pipeline, configuration loaders, and unit tests." |
| **PyTorch** | "RF-DETR and most of our detectors run on PyTorch, and I used PyTorch directly to handle model weights, checkpoint loading, and weight averaging for EMA Weight Soup." |
| **RF-DETR** | "RF-DETR is a real-time Transformer-based object detector from Roboflow using a DINOv2 backbone, and its Medium variant achieved the highest accuracy in our benchmark." |
| **YOLO** | "We trained and evaluated YOLO26x and YOLOv11 from Ultralytics as strong CNN-based baselines to compare against Transformer-based detectors like RF-DETR." |
| **Torchvision** | "We used Torchvision to run standard two-stage and one-stage baselines—Faster R-CNN, FCOS, and RetinaNet—under the same COCO evaluation protocol." |
| **Modal (GPU)** | "Modal is our serverless cloud GPU platform where we run detached training and standardized evaluation on NVIDIA A100 GPUs with persistent storage volumes." |
| **Roboflow** | "We used Roboflow to store, annotate, split (70/20/10), and export our 14,810-image cooking-ingredient dataset in COCO format." |

---

## 3. Key Numbers Cheat Sheet (Memorize These)

- **Dataset:** `14,810` images (`640×640`), `32` classes, `38,010` bounding boxes.
- **Split (70/20/10):** `10,353` train / `2,976` validation / `1,481` test.
- **Models Benchmarked:** `8` models (`RF-DETR-Medium`, `RT-DETR-L`, `YOLO26x`, `YOLOv11`, `FCOS`, `Faster R-CNN ResNet50`, `RetinaNet`, `Faster R-CNN MobileNetV3`).
- **RF-DETR-Medium Accuracy:**
  - CV baseline table: `0.8815 mAP@50-95`, `0.9863 mAP@50` (`39.09 GFLOPs`, `33.60M` params).
  - Controlled `rfdetr==1.11.2` baseline: `0.8783 mAP@50-95`, `0.9866 mAP@50`, `48.40 FPS`.
  - With **EMA Greedy Weight Soup** (1 seed): **`0.8806 mAP@50-95`** (`+0.0023`), `0.9880 mAP@50`, `0` extra parameters or FLOPs.

---

## 4. Likely Professor Questions & Natural Spoken Answers

### Q1: What is the main goal of this project, and what was your role as Project Leader?
> "The goal is to accurately detect 32 raw cooking ingredients in an image so a downstream system can recommend traditional Mekong Delta recipes. As project leader, I coordinated the dataset setup, built the standardized 8-model benchmark, managed cloud GPU training on Modal, and led the model improvement experiments."

### Q2: Can you tell me about your dataset? How did you split it?
> "We have 14,810 images across 32 Vietnamese ingredient classes, annotated in COCO format on Roboflow. The dataset is split 70/20/10: 10,353 images for training, 2,976 for validation, and 1,481 for testing. All model selection, early stopping, and weight soup decisions are made strictly on the validation set, while the test set is locked and only used for final evaluation."

### Q3: Why did you compare 8 different models? Which ones did you include?
> "We wanted to compare both CNN-based and Transformer-based detectors fairly on our own dataset instead of guessing which one is best. We included Faster R-CNN (with ResNet50 and MobileNetV3), FCOS, RetinaNet, YOLOv11, YOLO26x, RT-DETR-L, and RF-DETR-Medium."

### Q4: Why did RF-DETR-Medium perform better than YOLO and Faster R-CNN?
> "RF-DETR combines a strong DINOv2 Vision Transformer backbone with a real-time DETR decoder, which helps it capture global context and handle overlapping ingredients well without needing NMS post-processing. On our dataset, RF-DETR-Medium reached the highest accuracy among all 8 models—0.8815 mAP@50-95—while using only 39.09 GFLOPs, which is about 2.7 times fewer FLOPs than YOLO26x."

### Q5: Did RF-DETR-Medium beat the other 7 models in every single metric?
> "It achieved the highest accuracy (`mAP@50-95`, `mAP@50`, and `Precision`) among all 8 models. However, YOLOv11 is much smaller and faster—only 2.6 million parameters and 3.24 GFLOPs—at the cost of lower accuracy (`0.8601`). So RF-DETR-Medium gives us the best overall accuracy-speed trade-off."

### Q6: What is the difference between `mAP@50` and `mAP@50-95`?
> "`mAP@50` checks if a predicted box has at least 50% overlap (IoU ≥ 0.50) with the ground truth, so it mainly measures whether the model found the right object. `mAP@50-95` averages across 10 stricter IoU thresholds from 0.50 to 0.95, so it also measures how tightly the bounding box fits the object. Our `mAP@50` is already around 98.7%, so the main challenge is tight box localization at higher IoU thresholds."

### Q7: How did you ensure the 8-model comparison was fair and standardized?
> "All 8 models were evaluated using a single shared script (`common_evaluate.py`) on the exact same 1,481 test images at 640×640 resolution and batch size 1, using `pycocotools` (`COCOeval`). The script also checks dataset integrity and library versions so results from different runs can be compared safely."

### Q8: How did you automate training and evaluation on Modal?
> "Instead of manually running notebooks, I packaged the training and evaluation environment into Modal container images with pinned library versions and YAML/JSON config files. With one detached command, Modal pulls the dataset from Roboflow, trains on an A100 GPU, automatically saves `best.pth` and full checkpoints to a persistent Volume—even if a job stops—and generates structured JSON, CSV, and chart reports."

### Q9: Why did you mention "reproducible experiments" on your CV?
> "Because in deep learning, small changes in library versions, random seeds, or image resizing can shift mAP. In fact, we discovered that upgrading `rfdetr` to `1.11.2` changed its default augmentation backend and shifted our baseline from 0.8815 to 0.8783. So we pinned library versions, locked training hyperparameters (`640×640`, 80 max epochs, patience 10, seed 42), and re-ran the baseline in the exact same environment."

### Q10: You mentioned "automatic checkpoint saving". How does that help?
> "Training for up to 80 epochs on an A100 takes several hours. Our pipeline saves full checkpoints periodically and on interruption signals (`SIGTERM`), syncing them to a Modal Volume. That prevents losing GPU hours if a cloud container times out or disconnects."

### Q11: What are you currently doing to improve the baseline model?
> "I am applying **EMA Greedy Weight Soup**, a weight-space ensembling technique. During training, a model near convergence oscillates around a flat loss basin across epochs. Instead of keeping only a single `best.pth` epoch, we keep the top-5 EMA checkpoints by validation score and greedily average their weights—keeping a checkpoint only if it improves validation `mAP@50-95`."

### Q12: Why is averaging checkpoints from the same training run valid? Wouldn't averaging weights break the model?
> "Averaging two completely unrelated models would fail, yes. But checkpoints from the late epochs of the same training trajectory already lie in the same loss basin. Averaging them smooths out per-epoch noise—especially useful for manually annotated bounding boxes—without adding any parameters or slowing down inference."

### Q13: How much did EMA Greedy Weight Soup improve your model? Is it statistically proven yet?
> "Under the same `rfdetr 1.11.2` environment, it improved `mAP@50-95` from `0.8783` to `0.8806` (`+0.0023`) and `mAP@50` to `0.9880` with zero extra inference cost. However, to be scientifically honest, `+0.0023` on a single random seed is still within single-seed variance. Next, I plan to run at least 3 random seeds for both the baseline and the soup model and verify with paired bootstrap confidence intervals."

### Q14: What was the hardest technical challenge in this project?
> "Keeping the experiments strictly fair and reproducible. Even a minor library upgrade (`rfdetr 1.11.2`) shifted the baseline mAP by 0.0032, and comparing single-seed runs can be misleading. Setting up a pinned cloud pipeline, automated checks, and disciplined validation-only selection took the most effort."

### Q15: How does your experience in this project connect to research at JAIST?
> "Working on this project taught me that good research is not just about getting a higher number—it is about strict verification, reproducibility, and honest error analysis. I know JAIST—and especially Professor Ogata's lab—values formal rigor and reliability. I want to bring my engineering and ML background to learn more systematic verification and research methodology at JAIST."

---

## 5. Useful Spoken Phrases During the Interview

- **If you need 2 seconds to think:** *"That is a very good question. Let me organize my thoughts briefly."*
- **If you didn't catch the question:** *"Could you please repeat or rephrase that question?"*
- **If you are not 100% sure about a detail:** *"To be honest, I have not tested that specific case yet, so I cannot claim it for certain—but based on what we observed, I would verify it by..."*
