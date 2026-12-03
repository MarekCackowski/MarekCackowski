<div align="center">

# Marek Cackowski
### Junior Machine Learning Engineer | Deep Learning & Multimodal Systems

*Designing adaptive ML pipelines and cognitive funnels that route routine cases to fast models—reserving heavy Deep Learning compute for high-risk and ambiguous edge cases.*

</div>

---

### Tech Stack

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit_Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/SQL-003B57?style=flat-square&logo=mysql&logoColor=white" />
  <img src="https://img.shields.io/badge/MongoDB-47A248?style=flat-square&logo=mongodb&logoColor=white" />
  <img src="https://img.shields.io/badge/Redis-DC382D?style=flat-square&logo=Redis&logoColor=white" />
  <img src="https://img.shields.io/badge/MinIO-C72026?style=flat-square&logo=minio&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
</p>

---

### Engineering Approach

- **Compute-Aware Architectures:** Building multi-stage cascades and uncertainty routers instead of running expensive neural networks blindly on every sample.
- **Multimodal & Hybrid Modeling:** Combining tabular ensembles, spatial 2D/3D computer vision, graph networks, and character-level transformers.
- **Production-First Execution:** Decoupling lightweight APIs from heavy GPU inference via asynchronous workers, real-time WebSockets, and containerized storage.

---

### Flagship Projects

#### 1. [TBI Clinical Decision Support System](https://github.com/MarekCackowski/TBI)
> **Multimodal ICU triage architecture predicting physiological deterioration through a 5-stage cognitive funnel engineered to not miss critical patients while the recovery window is still open.**

```text
[EHR Telemetry] ──▶ Stage 1: Tabular NAS Ensemble (Fast Triage)
                         ├── (Clear-Cut / Certain — Skip Compute) ──────────────────────┐
 (Borderline / Anomaly)  │                                                              │
                         ▼                                                              │
                    Stage 2: Isolation Forest & GMM ──▶ Stage 3: Specialist Pool        │
                                                             ├── (Resolved) ────────────┤
                                      (Critical Last Resort) │                          │
                                                             ▼                          │
                                                        Stage 4: 3D CT Vision           │
                                                             │                          │
                                                             ▼                          │
 [GNN Drug Graphs + Bayesian Trajectories] ──▶ Stage 5: EBM Meta-Judge ◀────────────────┘
```

- **Core Impact:** Minimizes false negatives in critical care while avoiding unnecessary 3D volumetric inference on clear-cut patients.

<details>
<summary><b>Deep Dive: Cognitive Funnel & Model Architecture</b></summary>

- **Stage 1 — Initial Rapid Screening (Dynamic Tabular NAS):** All patients are first evaluated by a stacking ensemble dynamically optimized by Optuna. It processes EHR telemetry to resolve clear-cut cases instantly:
  - **XGBoost:** Provides precise residual regularization to prevent overfitting on noisy medical telemetry.
  - **LightGBM:** Utilizes leaf-wise growth optimized to capture non-linear interactions across high-dimensional features.
  - **CatBoost:** Employs symmetrically built trees to heavily penalize over-segmentation on severe minority mortality classes.
  - **TabNet:** Applies sequential attention mechanisms to mimic human feature selection and reasoning.
  - **BernoulliNB (Red Flag Expert):** Acts as a high-sensitivity binary filter for critical clinical thresholds.
- **Stage 2 — Intermediate Phenotype Routing:** Standard decision trees split feature space along strict right angles, failing on complex borderline patients. An **Isolation Forest** isolates out-of-distribution anomalies, while a **Gaussian Mixture Model** performs soft clustering to route ambiguous cases to specialized mathematical paradigms.
- **Stage 3 — Targeted Specialist Models:** High-risk, ambiguous cases are delegated to a grid-searched pool of experts:
  - **HistGradientExpert:** Optimized for residual patterns and complex decision boundaries on highly dense feature subsets.
  - **NonLinear SVM:** Projects borderline cases into higher-dimensional spaces using a balanced kernel to find smooth geometric separation where standard trees break down.
  - **NonLinear MLP:** Models continuous, dense interactions of metabolic collapse for patients in profound neurogenic shock.
  - **ClinicalProfileExpert (LogReg + KNN):** A soft voting ensemble combining calibrated linear risk weights with the physiological distance to historical records.
- **Stage 4 — On-Demand Spatial Vision:** Reserved for the most complex cases, deploying deep learning backbones to extract structural pathologies directly from raw CT scans:
  - **ResNet50 + CRNN:** Multilabel classification of hemorrhages and tracking the 3D spatial dynamics of mass lesions across slices.
  - **DenseNet 3D + ViT:** Captures global spatial context across volumetric slices to instantly detect calvarial and skull base fractures.
  - **UNet ➔ EfficientNet:** Precision extraction of the corpus callosum to detect microscopic diffuse axonal injuries.
- **Stage 5 — Holistic Judge & Longitudinal Monitoring:** Aggregates visual and clinical logits into a final Meta-Judge that actively optimizes for maximum Negative Predictive Value. Continuously supported by **Graph Neural Networks** modeling pharmacological interactions and a **Bayesian Trajectory Monitor** tracking physiological risk decay over time.

</details>

---

#### 2. [Handwritten Text Recognition](https://github.com/MarekCackowski/Handwritten-Text-Recognition)
> **Multi-stage cognitive vision-language cascade engineered to transcribe degraded handwriting and complex Polish diacritics by routing only uncertain character crops through geometric verification before context-aware semantic correction.**

```text
[Page Image] ──▶ Stage 1: Layout & Word Segmentation ──▶ Stage 2: ResNet-CRNN + STN (CTC)
                                                               ├── (Confident — Skip CapsNet) ────────────────────┐
                            (High Entropy / Ambiguous Regions) │                                                  │
                                                               ▼                                                  │
                                                          Stage 3: Dubious Crops & DeepCapsNet (Deep Fusion)      │
                                  (Refined Chars + <unc> Tags) │                                                  │
                                                               ▼                                                  │
                                                          Stage 4: ByT5-LoRA + Semantic Veto (Context-Aware) ◀────┘
                                                               │
                                                               ▼
                                                          [Final Verified Transcript]
```

- **Core Impact:** Bridges full-page layout segmentation, word-level optical recognition, targeted geometric verification on uncertain character crops, and bilingual sentence-level language modeling while avoiding heavy capsule routing on confident predictions.

<details>
<summary><b>Deep Dive: Cognitive Funnel & Model Architecture</b></summary>

- **Stage 1 — Layout & Word Segmentation:** Prepares degraded page scans and isolates individual text lines and word units before optical recognition:
  - **Adaptive Preprocessing:** Applies K-Means contrast enhancement, shadow removal, PCA skew correction, and multi-profile binarization (Sauvola, Wolf–Jolion, Phansalkar) to clean noisy scans.
  - **PageToLineSegmentor:** Uses downscaled Seam Carving with dynamic programming to trace optimal text-line boundaries without slicing through ascenders or descenders.
  - **LineToWordSegmentor:** Corrects cursive slant (Vinciarelli deslanting) and groups character components into atomic word crops based on adaptive x-height word-gap thresholds.
- **Stage 2 — Sequential Vision Baseline (`ResNet-18 + ScRN_STN + BiLSTM`):** Performs fast word-level optical recognition and routes only uncertain character spans downstream:
  - **ScRN_STN:** Applies a Spatial Transformer Network to rectify warped and skewed handwriting geometry prior to feature extraction.
  - **ResNet-18 + CRAM:** Preserves vertical character proportions while filtering background noise via channel and spatial attention blocks.
  - **BiLSTM + CTC Uncertainty Router:** Decodes character sequences while computing a per-timestep Shannon entropy map and a 1024-dimensional deep context vector—allowing confident words to bypass capsule verification.
- **Stage 3 — Targeted Geometric Verification (`DeepCapsNet + Deep Fusion`):** Reserved for high-entropy, ambiguous character regions (*Dubious Regions*) flagged by the CRNN:
  - **Deep Fusion Routing:** Combines raw 64×64 character crops with the 1024-dimensional CRNN context vector to disambiguate ligatures and visually similar Polish diacritics.
  - **GVFBalloonFilter & SSIM Loss:** Reconstructs degraded or broken ink strokes during capsule routing and tags unresolved spans with `<unc>` tokens for downstream context recovery.
- **Stage 4 — Context-Aware Semantic Correction (`ByT5-LoRA + Semantic Veto`):** Consolidates word hypotheses into full handwritten lines for sentence-level linguistic refinement:
  - **ByT5-LoRA Transformer:** Operates at the byte/character level with LoRA adapters to reconstruct corrupted words and `<unc>` spans using surrounding sentence context across Polish (`<pl>`) and English (`<en>`).
  - **Semantic Veto Guard:** Constrains character edits against empirical confusion matrices (`smart_confusion_matrix`) to prevent neural hallucinations.
- **Datasets & Production Infrastructure:** Evaluated on English (**IAM**) and Polish (**PHSF / Inwokacja**) handwriting stored in **HDF5** datasets with **CER/WER** tracking in **MLflow**, served asynchronously via **FastAPI**, **Celery**, **Redis**, **MinIO**, and **MongoDB**.

</details>
</details>
