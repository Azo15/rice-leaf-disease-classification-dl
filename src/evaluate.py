"""Shared evaluation utilities for all models (Custom CNN & Transfer Learning).

Computes all required metrics from proje_dokuman.pdf:
- Train / Val / Test Accuracy
- Balanced Accuracy, MCC, Precision, Recall, F1-Score, ROC AUC
- Training curves, Confusion Matrix, Classification Report, Multiclass ROC Curve
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def plot_training_history(history_dict: dict, model_name: str, out_dir: Path) -> None:
    """Plot and save training/validation accuracy and loss curves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history_dict["accuracy"], label="Train Accuracy", marker="o", ms=3)
    axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", marker="o", ms=3)
    axes[0].set_title(f"{model_name} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", marker="o", ms=3)
    axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss", marker="o", ms=3)
    axes[1].set_title(f"{model_name} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_training_curves.png", dpi=150)
    plt.close()


def evaluate_model(
    model,
    test_ds,
    class_names: list[str],
    model_name: str,
    history_dict: dict,
    fig_dir: Path = Path("outputs/figures"),
    metric_dir: Path = Path("outputs/metrics"),
) -> dict:
    """Run full test-set evaluation and save metrics, confusion matrix, and ROC curves."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    y_true_batches = []
    y_prob_batches = []
    for x_batch, y_batch in test_ds:
        y_true_batches.append(np.argmax(y_batch.numpy(), axis=1))
        y_prob_batches.append(model.predict(x_batch, verbose=0))

    y_true = np.concatenate(y_true_batches, axis=0)
    y_prob = np.concatenate(y_prob_batches, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    # Required metrics
    test_acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    roc_auc_macro = float(
        roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
    )

    cls_report_text = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    cls_report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    # 1. Training curves
    plot_training_history(history_dict, model_name, fig_dir)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close()

    # 3. Multiclass ROC Curve
    plt.figure(figsize=(7.5, 6))
    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        auc_i = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, lw=2, label=f"{cls} (AUC = {auc_i:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.title(f"{model_name} - Multiclass ROC Curve (Macro AUC = {roc_auc_macro:.4f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / f"{model_name}_roc_curve.png", dpi=150)
    plt.close()

    results = {
        "model_name": model_name,
        "train_accuracy_best": float(max(history_dict["accuracy"])),
        "val_accuracy_best": float(max(history_dict["val_accuracy"])),
        "test_accuracy": test_acc,
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "roc_auc_macro": roc_auc_macro,
        "classification_report": cls_report_dict,
    }

    with open(metric_dir / f"{model_name}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n=== {model_name} Test Results ===")
    print(f"Train Acc (best):  {results['train_accuracy_best']:.4f}")
    print(f"Val Acc (best):    {results['val_accuracy_best']:.4f}")
    print(f"Test Accuracy:     {test_acc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"MCC:               {mcc:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall (macro):    {recall_macro:.4f}")
    print(f"F1-Score (macro):  {f1_macro:.4f}")
    print(f"ROC AUC (macro):   {roc_auc_macro:.4f}")
    print("\nClassification Report:\n", cls_report_text)

    return results
