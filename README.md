# Rice Leaf Disease Classification (YAZ20411 Deep Learning Term Project)

**Group:** GRP.26 (`5230505081 Azo İsmail`, `5230505095 Askat Kairatovich Adilbekov`, `5230505100 Fazl Rahman Sabawoon`)  
**Dataset:** DATASET-3 (`Rice Leaf Disease` — 4 classes, 5,932 images: `Bacterialblight`, `Blast`, `Brownspot`, `Tungro`)

---

## Key Highlights & Engineering Decisions

1. **Leak-Free Group-Aware Stratified Split (`70% / 10% / 20%`):**
   - Exploratory Data Analysis revealed that the 5,932 images come from **1,101 unique source leaf groups** with augmented copies (`BLAST1_001`..`BLAST9_001`, etc.) and **156 RGBA** images alongside `RGB` images of varying resolutions (`300x300` vs `Tungro` varying sizes).
   - We merged source groups by filename ID + perceptual `dhash` (Union-Find) before splitting into **Train (4,102 / 69.15%)**, **Validation (526 / 8.87%)**, and **Test (1,304 / 21.98%)** with **0 group leakage** and **0 dHash leakage**, and standardized all images to `224x224 RGB`.
2. **Custom CNN + Optuna Hyperparameter Optimization:**
   - Designed a 4-block CNN (`Conv2D` → `BatchNormalization` → `ReLU` → `MaxPooling2D` → `GlobalAveragePooling2D` → `Dense` → `Dropout` → `Softmax`) with train-only data augmentation.
   - Tuned 5 hyperparameters with **Optuna** (`learning_rate=0.0001`, `batch_size=16`, `optimizer=rmsprop`, `dropout_rate=0.5`, `dense_units=64`), improving Test Accuracy from **76.30% → 81.67%** (+5.37 pts) and MCC from **0.6859 → 0.7551**.
3. **Transfer Learning Benchmark (`keras.applications`):**
   - Benchmarked 4 architectures (`MobileNetV2`, `ResNet50`, `EfficientNetB0`, `DenseNet121`) using 2-phase training (Feature Extraction + Fine-Tuning of top 30 layers with frozen BatchNorm).
   - **Best Model:** `ResNet50 (TL)` achieved **84.05% Test Accuracy**, **85.10% Balanced Accuracy**, **0.7924 MCC**, **0.8435 Macro F1**, and **0.9719 ROC AUC**.
4. **Explainable Streamlit Web Application:**
   - Deployed `ResNet50 (TL)` and `Tuned Custom CNN` in an interactive Streamlit app featuring **Grad-CAM** heatmap overlays, class probability charts, disease management guidance, and full 6-model benchmark visualizations.

---

## Final Model Comparison (Leak-Free Test Set, N = 1,304)

| Model | Train Acc | Val Acc | Test Acc | Balanced Acc | MCC | Precision | Recall | F1 (Macro) | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 (TL)** | 1.0000 | 0.9259 | **0.8405** | **0.8510** | **0.7924** | **0.8495** | **0.8510** | **0.8435** | **0.9719** |
| **DenseNet121 (TL)** | 0.9751 | 0.8802 | 0.8298 | 0.8382 | 0.7751 | 0.8334 | 0.8382 | 0.8326 | 0.9539 |
| **EfficientNetB0 (TL)** | 0.9949 | 0.9125 | 0.8267 | 0.8362 | 0.7716 | 0.8321 | 0.8362 | 0.8301 | 0.9683 |
| **Tuned Custom CNN (Optuna)** | 0.9756 | 0.9087 | 0.8167 | 0.8194 | 0.7551 | 0.8282 | 0.8194 | 0.8211 | 0.9335 |
| **Baseline Custom CNN** | 0.9968 | 0.9411 | 0.7630 | 0.7694 | 0.6859 | 0.7918 | 0.7694 | 0.7735 | 0.9172 |
| **MobileNetV2 (TL)** | 0.9927 | 0.8099 | 0.7408 | 0.7428 | 0.6538 | 0.7339 | 0.7428 | 0.7368 | 0.9423 |

---

## How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run EDA & Leak-Free Split (if starting from `Rice Leaf Disease.zip`)
```bash
python src/eda.py
python -m src.split_data
```

### 3. Train on Google Colab (T4 GPU)
- `notebooks/01_custom_cnn_colab.ipynb` — Baseline Custom CNN
- `notebooks/02_optuna_tuning_colab.ipynb` — Optuna hyperparameter search & Tuned Custom CNN
- `notebooks/03_transfer_learning_colab.ipynb` — 4 Keras Transfer Learning models

### 4. Aggregate Cross-Model Comparison
```bash
python -m src.compare_models
```

### 5. Launch the Interactive Streamlit Web App
Place `tl_resnet50.keras` (and optionally `tuned_custom_cnn.keras`) inside `models/`, then run:
```bash
python -m streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
├── app/
│   ├── sample_images/              # 4 test samples for instant demo
│   └── streamlit_app.py            # Interactive Streamlit + Grad-CAM web app
├── data/
│   └── splits.csv                  # Reproducible split manifest (0 leakage)
├── docs/
│   ├── presentation_qa_notes.md    # Oral defense Q&A study guide (TR)
│   └── project_report_draft.md     # Full Turkish term project report draft
├── models/                         # Saved .keras weights (ignored in git)
├── notebooks/                      # Google Colab training notebooks
├── outputs/
│   ├── figures/                    # EDA, training curves, CM, ROC, comparison charts
│   └── metrics/                    # JSON metrics & CSV/MD comparison tables
├── src/
│   ├── models/
│   │   ├── custom_cnn.py           # Baseline/Tuned CNN architecture
│   │   └── transfer_learning.py    # 4 Keras Applications backbones + fine-tuning
│   ├── compare_models.py           # Cross-model table & visualization generator
│   ├── data_loader.py              # tf.data.Dataset pipeline
│   ├── eda.py                      # Dataset integrity, resolution & group analysis
│   ├── evaluate.py                 # Required metrics, CM, ROC curves
│   ├── inference.py                # Model prediction & Grad-CAM explainability
│   ├── split_data.py               # Group + dHash stratified splitter
│   └── tune_cnn.py                 # Optuna optimization module
├── proje_dokuman.pdf               # Official project specification
└── requirements.txt
```
