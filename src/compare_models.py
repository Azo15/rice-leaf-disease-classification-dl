"""Aggregate and visualize evaluation metrics across all 6 trained models."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRIC_DIR = Path("outputs/metrics")
FIG_DIR = Path("outputs/figures")

MODEL_DISPLAY_NAMES = {
    "baseline_custom_cnn": "Baseline Custom CNN",
    "tuned_custom_cnn": "Tuned Custom CNN (Optuna)",
    "tl_mobilenetv2": "MobileNetV2 (TL)",
    "tl_resnet50": "ResNet50 (TL)",
    "tl_efficientnetb0": "EfficientNetB0 (TL)",
    "tl_densenet121": "DenseNet121 (TL)",
}

CLASSES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]


def run_comparison() -> None:
    """Load all model JSON results, build summary tables, and plot comparison figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)

    overall_rows = []
    class_f1_rows = []

    for key, display_name in MODEL_DISPLAY_NAMES.items():
        path = METRIC_DIR / f"{key}_results.json"
        if not path.exists():
            print(f"[WARN] Missing results file: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        overall_rows.append(
            {
                "Model": display_name,
                "Train Acc": round(data["train_accuracy_best"], 4),
                "Val Acc": round(data["val_accuracy_best"], 4),
                "Test Acc": round(data["test_accuracy"], 4),
                "Balanced Acc": round(data["balanced_accuracy"], 4),
                "MCC": round(data["mcc"], 4),
                "Precision": round(data["precision_macro"], 4),
                "Recall": round(data["recall_macro"], 4),
                "F1 (Macro)": round(data["f1_macro"], 4),
                "ROC AUC": round(data["roc_auc_macro"], 4),
            }
        )

        report = data["classification_report"]
        cls_row = {"Model": display_name}
        for cls in CLASSES:
            cls_row[cls] = round(report[cls]["f1-score"], 4)
        class_f1_rows.append(cls_row)

    summary_df = pd.DataFrame(overall_rows).sort_values("Test Acc", ascending=False)
    class_f1_df = pd.DataFrame(class_f1_rows).set_index("Model").loc[summary_df["Model"]]

    summary_df.to_csv(METRIC_DIR / "model_comparison.csv", index=False)
    class_f1_df.to_csv(METRIC_DIR / "per_class_f1_comparison.csv")

    md_lines = [
        "# Model Performance Comparison (Test Set, N = 1,304)\n\n",
        summary_df.to_markdown(index=False),
        "\n\n## Per-Class F1-Score Comparison\n\n",
        class_f1_df.reset_index().to_markdown(index=False),
        "\n",
    ]
    with open(METRIC_DIR / "model_comparison.md", "w", encoding="utf-8") as f:
        f.writelines(md_lines)

    # 1. Overall Metrics Grouped Bar Chart
    plot_cols = ["Test Acc", "Balanced Acc", "MCC", "F1 (Macro)", "ROC AUC"]
    melted = summary_df.melt(
        id_vars="Model", value_vars=plot_cols, var_name="Metric", value_name="Score"
    )
    plt.figure(figsize=(13, 6))
    ax = sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis")
    plt.title("Model Comparison Across All Required Test Metrics", fontsize=14, pad=12)
    plt.ylim(0.55, 1.03)
    plt.xticks(rotation=15, ha="right")
    plt.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2, rotation=90)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison_metrics.png", dpi=150)
    plt.close()

    # 2. Per-Class F1 Heatmap
    plt.figure(figsize=(9, 5.2))
    sns.heatmap(
        class_f1_df,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        vmin=0.60,
        vmax=1.00,
        linewidths=0.5,
    )
    plt.title("Per-Class Test F1-Score Across All 6 Models", fontsize=13, pad=10)
    plt.ylabel("")
    plt.xlabel("Rice Leaf Disease Class")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison_per_class_f1.png", dpi=150)
    plt.close()

    print("\n=== Final 6-Model Comparison ===")
    print(summary_df.to_string(index=False))
    print("\n=== Per-Class F1-Score ===")
    print(class_f1_df.to_string())


if __name__ == "__main__":
    run_comparison()
