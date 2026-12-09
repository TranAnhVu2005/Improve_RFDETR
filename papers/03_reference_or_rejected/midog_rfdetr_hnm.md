# RF-DETR for Robust Mitotic Figure Detection: A MIDOG 2025 Track 1 Approach

**Piotr** **Giedziun**1,2**,** **Jan** **Sołtysik**2**,** **Mateusz** **Górczany**2**,** **Norbert** **Ropiak**1,2**,** **Marcin** **Przymus**1,2**,** **Piotr** **Krajewski**2**,** **Jarosław**

**Kwiecien´**2**,** **Artur** **Bartczak**3,4**,** **Izabela** **Wasiak**5**,** **and** **Mateusz** **Maniewski**6,7,8

1Wrocław University of Science and Technology, Wroclaw, Poland 2Cancer Center Sp. z o. o., Wroclaw, Poland

3Hospital for Lung Diseases - Rebirth, Zakopane, Poland 4Maria Sklodowska-Curie National Research Institute of Oncology, Krakow, Poland

5Pathology Department, 10th Military Research Hospital in Bydgoszcz, Poland

6Department of Tumor Pathology and Pathomorphology, Oncology Centre Prof. Franciszek Łukaszczyk Memorial Hospital, Bydgoszcz, Poland

7Doctoral School of Medical and Health Sciences, Nicolaus Copernicus University in Torun,´ Bydgoszcz, Poland

8Department of Obstetrics, Gynaecology and Oncology, Collegium Medicum in Bydgoszcz, Nicolaus Copernicus University in Torun, Poland

Mitotic figure detection in histopathology images remains chal- These results highlight both the progress made in domain lenging due to significant domain shifts across different scan- generalization and the remaining gap toward clinical applica- ners, staining protocols, and tissue types. This paper presents bility. Recent approaches have explored various strategies in- our approach for the MIDOG 2025 challenge Track 1, focus- cluding domain adversarial training, extensive data augmen- ing on robust mitotic figure detection across diverse histological tation, and ensemble methods to improve cross-domain per- contexts. While we initially planned a two-stage approach com-

formance ([4)](#bibliography). bining high-recall detection with subsequent classification re- finement, time constraints led us to focus on optimizing a single- In this work, we present our approach to the MIDOG 2025 stage detection pipeline. We employed RF-DETR (Roboflow challenge Track 1. Our initial strategy involved develop- Detection Transformer) with hard negative mining, trained on ing a two-stage pipeline: first, a high-recall detection stage MIDOG++ dataset. On the preliminary test set, our method to identify all potential mitotic figure candidates, followed achieved an F1 score of 0.789 with a recall of 0.839 and preci- by a specialized classification stage to filter false positives sion of 0.746, demonstrating effective generalization across un- and improve precision. This approach was motivated by seen domains. The proposed solution offers insights into the im- the observation that detection and fine-grained classification portance of training data balance and hard negative mining for might benefit from different architectural designs and train- addressing domain shift challenges in mitotic figure detection. ing strategies. However, due to time constraints in the chal- **MIDOG** **\|** **mitotic** **figure** **detection** **\|** **domain** **generalization** **\|** **RF-DETR** **\|** **object** lenge timeline, we focused our efforts on optimizing the first **detection** stage – the detection component - which ultimately served as **Correspondence:** ***piotr.giedziun@cancercenter.ai*** our complete solution.

Our final approach leverages RF-DETR (Roboflow Detection

**Introduction** Transformer), a transformer-based detection architecture that

employs deformable attention mechanisms and a DINOv2

Mitotic figure (MF) detection is a crucial component in can- backbone. This architecture was selected for its demonstrated cer grading and prognosis assessment, reflecting tumor pro- strength in detecting ambiguous objects with high morpho- liferation. In breast cancer specifically, this metric is cen- logical similarity to background elements. ([5)](#bibliography). tral to grading ([1)](#bibliography). Yet substantial inter- and intra-observer

discrepancies persist—both in selecting the mitotic count re- gion of interest (MC-ROI) and in distinguishing MFs from **Datasets**

# [arXiv:2509.02599v1 \[eess.IV\] 29 Aug 2025](https://arxiv.org/abs/2509.02599v1)mitotic-like figures (apoptotic cells, compressed nuclei, cel- Our training pipeline was meant to utilize multiple publicly

lular debris) - and are compounded by variability across labs, available mitotic figure detection datasets to ensure broad do- scanners, and stains. Computer assistance may help reduce main coverage:

this variability and improve standardization and MF detec- MIDOG++ Dataset: The primary training resource, con- tion ([2)](#bibliography). taining 11,937 mitotic figure annotations across 503 cases The MIDOG challenge series has emerged as a benchmark from seven tumor types (nine domain variants) ([6)](#bibliography). This for evaluating the robustness of mitotic figure detection al- dataset encompasses various tumor types including human gorithms under domain shift conditions. The 2025 edition breast carcinoma, canine lung adenocarcinoma, and canine introduces additional complexities by expanding the scope tumors, captured using different scanners and staining proto- beyond traditional tumor hotspot regions to include challeng- cols. The diversity of this dataset forms the foundation for ing areas such as necrotic zones, inflammatory regions, and domain generalization.

non-tumor tissue ([3)](#bibliography). MITOS\_WSI\_CCMCT Dataset: A comprehensive collec- Previous MIDOG challenges have demonstrated the diffi- tion of 32 fully annotated whole-slide images of canine cu- culty of this task, with top-performing algorithms in MIDOG taneous mast cell tumors, containing over 40,000 mitotic fig- 2022 achieving top F1 score of 0.764 on unseen domains. ure annotations ([7)](#bibliography). This dataset is particularly valuable for

Giedziun _et_ _al._ \| 1

its exhaustive annotations across entire slides, including non- hotspot regions that contain challenging morphological pat- terns.

MITOS\_WSI\_CMC Dataset: Comprising 21 fully anno- tated whole-slide images of canine mammary carcinoma ([7)](#bibliography), this dataset provides additional domain variety in tissue mor- phology and staining characteristics.

SPIDER Dataset: We utilized SPIDER-Skin and SPIDER- Breast subsets from the Multi-Organ Supervised Pathology Dataset ([8)](#bibliography) to extract necrosis regions for hard negative min- ing. We extracted 5,000 regions of 360×360 pixels (center crop) from annotated necrotic areas to boost true negative de- tection in challenging tissue regions.

We have processed these datasets and created train, valid, and test splits (0.7, 0.15, 0.15) with 380×380 px patches.

**Methods** **Model** **Architecture.** We used RF-DETR as the base detec- tion architecture. Attempts to adapt it for small, rare objects - by varying the numbers of samples and queries - did not im- prove metrics. In a patch-size ablation, 380×380 patches per- formed best; using 896×896 patches decreased the F1 score.

**Training** **Strategy.** Training was performed using the AdamW optimizer with a cosine learning rate schedule. We employed standard data augmentation techniques including: random horizontal and vertical flips, random resize to 400, 500, 600, and random size crop to 384.

The model was trained for 50 epochs with early stopping based on validation performance on mAP50. We used batch sizes ranging from 4 to 32, with gradient accumulation steps inversely scaled (8 steps for batch size 4, down to 2 steps for batch size 32) to maintain an effective batch size of 32-64 while accommodating GPU memory constraints.

**Best** **performing** **model.** We trained RF-DETR variants (Nano, Small, Medium, Base, Large) on various subsets and combinations of the datasets described above. Our top- performing model was RF-DETR–Large with an exponen- tial moving average (EMA) of the weights (decay of 0.993), trained exclusively on MIDOG++.

Notably, the same architecture and hyperparameters applied to different training/validation splits of MIDOG++ produced lower scores, underscoring how the data/domain distribution across training, validation, and test sets critically influences performance.

Our second-best submission to the MIDOG 2025 challenge was RF-DETR–Base with EMA, trained only on the MI- DOG++ breast-cancer subset.

**Results** **Performance** **on** **Preliminary** **Test** **Set.** Our best model - RF-DETR Large was evaluated on the MIDOG 2025 prelimi- nary test set, providing a rigorous assessment of domain gen- eralization capabilities. The test set incorporates both tra- ditional regions of interest and challenging areas including necrosis and inflammation.

Overall Performance Metrics:

- F1 Score: 0.789
- Recall: 0.839
- Precision: 0.746

The high recall of 0.839 indicates that our model success- fully identifies the majority of true mitotic figures, while the precision of 0.746 suggests reasonable discrimination against false positives. The F1 score of 0.789 represents a balanced performance between these two metrics.

**Per-Domain** **Analysis.** The model demonstrated consistent performance across different tumor types in the preliminary test set. The relatively consistent F1 scores across tumor types (ranging from 0.767 to 0.810) suggest effective domain generalization. Notably, Tumor Type 2 showed the highest recall (0.896) but lower precision (0.671), indicating poten- tial differences in tissue characteristics that affect the false positive rate.

**Comparison** **with** **Initial** **Two-Stage** **Design.** While we were unable to complete the planned two-stage approach within the challenge timeline, our single-stage RF-DETR so- lution achieved competitive results. The high recall (0.839) suggests that the detection stage we optimized would have provided a strong foundation for the planned classification re- finement stage. The precision of 0.746, while respectable, in- dicates potential room for improvement that the second stage might have addressed.

**Discussion** Our results demonstrate that state-of-the-art detection models are able to achieve competitive performance in the mitosis detection problem.

**Key** **Findings.**

**Domain** **Balance** **is** **Crucial:** Exposure to different tissue types during training is vital for model performance. How- ever, the score of breast-only RF-DETR Base may suggest that exposure to different tissue types could be more impor- tant than to a specific cancer type.

**RF-DETR** **Architecture:** The transformer-based detection architecture demonstrated strong capability for small object detection in histopathology images.

**Normalization** **and** **Augmentation** **Techniques:** We evalu- ated multiple data normalization methods (Macenko, Multi- Macenko, Reinhard, Hematoxylin-only, Eosin-only) and augmentation techniques (CutMix, Gaussian blur). All of these approaches yielded lower F1 scores compared to train- ing on the unmodified dataset.

**Conclusion** We presented a single-stage approach for mitotic figure de- tection in the MIDOG 2025 challenge, achieving an F1 score of 0.789 on the preliminary test set. Fine-tuned RF- DETR detector with domain-balanced training and hard neg- ative mining demonstrated strong cross-domain generaliza- tion. The consistent performance across different tumor types validates our training strategy’s effectiveness. Future work should explore the potential benefits of the two- stage approach, combining high-recall detection with special- ized classification for false positive reduction. Furthermore, incorporating explicit domain adaptation techniques and test- time strategies could further improve robustness. As the field progresses toward clinical deployment, approaches that bal- ance accuracy, generalization, and computational efficiency will be essential for practical adoption in digital pathology workflows.

**ACKNOWLEDGEMENTS** We thank the organizers of the MIDOG 2025 challenge for providing this valuable benchmark and the computational pathology community for making datasets pub- licly available.

# Bibliography

1. P J van Diest, E van der Wall, and J P A Baak. Prognostic value of proliferation in invasive breast cancer: a review. _Journal_ _of_ _Clinical_ _Pathology_, 57(7):675–681, 2004. ISSN 0021-

9746\. doi: 10.1136/jcp.2003.010777.

2. Christof A. Bertram, Marc Aubreville, Taryn A. Donovan, Alexander Bartel, Frauke Wilm, Christian Marzahl, Charles-Antoine Assenmacher, Kathrin Becker, Mark Bennett, Sarah Corner, Brieuc Cossic, Daniela Denk, Martina Dettwiler, Beatriz Garcia Gonzalez, Corinne Gurtner, Ann-Kathrin Haverkamp, Annabelle Heier, Annika Lehmbecker, Sophie Merz, Er- ica L. Noland, Stephanie Plog, Anja Schmidt, Franziska Sebastian, Dodd G. Sledge, Re- becca C. Smedley, Marco Tecilla, Tuddow Thaiwong, Andrea Fuchs-Baumgartinger, Don- ald J. Meuten, Katharina Breininger, Matti Kiupel, Andreas Maier, and Robert Klopfleisch. Computer-assisted mitotic count using a deep learning–based algorithm improves inter- observer reproducibility and accuracy. _Veterinary_ _Pathology_, 59(2):211–226, 2022. doi:

10.1177/03009858211067478. PMID: 34965805.

3. Jonas Ammeling, Marc Aubreville, Sweta Banerjee, Christof A. Bertram, Katharina Breininger, Dominik Hirling, Peter Horvath, Nikolas Stathonikos, and Mitko Veta. Mitosis Do- main Generalization Challenge 2025. Zenodo, March 2025. doi: 10.5281/zenodo.15077361.
4. Marc Aubreville, Nikolas Stathonikos, Taryn A. Donovan, Robert Klopfleisch, Jonas Ammel- ing, Jonathan Ganz, Frauke Wilm, Mitko Veta, Samir Jabari, Markus Eckstein, Jonas An- nuscheit, Christian Krumnow, Engin Bozaba, Sercan Çayır, Hongyan Gu, Xiang ‘Anthony’ Chen, Mostafa Jahanifar, Adam Shephard, Satoshi Kondo, Satoshi Kasai, Sujatha Kotte, V.G. Saipradeep, Maxime W. Lafarge, Viktor H. Koelzer, Ziyue Wang, Yongbing Zhang, Sen Yang, Xiyue Wang, Katharina Breininger, and Christof A. Bertram. Domain generalization across tumor types, laboratories, and species — insights from the 2022 edition of the mi- tosis domain generalization challenge. _Medical_ _Image_ _Analysis_, 94:103155, 2024. ISSN

1361-8415. doi: https://doi.org/10.1016/j.media.2024.103155.

5. Ranjan Sapkota, Rahul Harsha Cheppally, Ajay Sharda, and Manoj Karkee. Rf-detr object detection vs yolov12 : A study of transformer-based and cnn-based architectures for single- class and multi-class greenfruit detection in complex orchard environments under label am-

biguity, 2025.

6. M. Aubreville, F. Wilm, N. Stathonikos, K. Breininger, T. A. Donovan, S. Jabari, C. A. Bertram, et al. A comprehensive multi-domain dataset for mitotic figure detection. _Scientific_ _Data_, 10

(1):484, 2023. doi: 10.1038/s41597-023-02327-4.

7. Marc Aubreville, Christof A. Bertram, Taryn A. Donovan, Christian Marzahl, Andreas Maier, and Robert Klopfleisch. A completely annotated whole slide image dataset of canine breast cancer to aid human breast cancer research. _Scientific_ _Data_, 7(1):417, November 2020.

ISSN 2052-4463. doi: 10.1038/s41597-020-00756-z.

8. Dmitry Nechaev, Alexey Pchelnikov, and Ekaterina Ivanova. Spider: A comprehensive multi- organ supervised pathology dataset and baseline models, 2025.

### RF-DETR for MIDOG 2025 bioR_χ_iv \| 3

---

[^2]: \| Giedziun _et_ _al._ RF-DETR for MIDOG 2025
