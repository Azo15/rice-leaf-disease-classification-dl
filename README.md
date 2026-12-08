# Rice Leaf Disease Classification (YAZ20411 Deep Learning Term Project)

**Group:** GRP.26  
**Dataset:** DATASET-3 (`Rice Leaf Disease` — 4 classes, 5,932 RGB images: `Bacterialblight`, `Blast`, `Brownspot`, `Tungro`)

## Project Overview

This repository contains the end-to-end deep learning pipeline for classifying rice leaf diseases:

1. **Exploratory Data Analysis (EDA) & Leak-Free Splitting:** Detecting augmented/grouped variants to prevent data leakage and applying a group-aware stratified split (`70% Train / 10% Val / 20% Test`).
2. **Custom CNN Architecture:** Designing and training a CNN from scratch (`Conv2D`, `BatchNormalization`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dropout`, `Softmax`) with `EarlyStopping` and `ModelCheckpoint`.
3. **Hyperparameter Optimization:** Optimizing key hyperparameters (learning rate, batch size, optimizer, dropout, filters/kernel size) using **Optuna**.
4. **Transfer Learning Comparison:** Training and benchmarking 4 pretrained models from `keras.io/api/applications/` (`MobileNetV2`, `ResNet50`, `EfficientNetB0`, `DenseNet121`) against our custom CNN.
5. **Comprehensive Evaluation:** Reporting Accuracy, Balanced Accuracy, MCC, Precision, Recall, F1-Score, Confusion Matrix, Classification Report, and ROC-AUC curves.
6. **User Application:** Deploying the best-performing model as an interactive **Streamlit** web app with confidence scores and Grad-CAM visual explanations.

## Directory Structure

```text
├── app/                # Streamlit web application
├── data/               # Dataset splits metadata (raw images & zip excluded via .gitignore)
├── docs/               # Project report drafts and presentation notes
├── models/             # Saved model configs and checkpoints (weights excluded via .gitignore)
├── outputs/
│   ├── figures/        # EDA plots, training curves, confusion matrices, ROC curves
│   └── metrics/        # Evaluation tables and JSON reports
├── src/                # Modular Python source code
├── proje_dokuman.pdf   # Official course project specification
└── requirements.txt    # Python dependencies
```
