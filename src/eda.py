"""Exploratory Data Analysis (EDA) for the Rice Leaf Disease dataset.

Checks image integrity, class distribution, resolution distribution,
exact/perceptual duplicate groups, and generates presentation-ready figures.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

RAW_DIR = Path("data/raw")
FIG_DIR = Path("outputs/figures")
METRIC_DIR = Path("outputs/metrics")

sns.set_theme(style="whitegrid", font_scale=1.05)


def extract_group_key(class_name: str, filename: str) -> str:
    """Derive the original-image group key from filename conventions.

    In this dataset, augmented variants share the trailing numeric ID
    (e.g., BLAST1_001.jpg .. BLAST9_001.jpg -> Blast_001,
    brownspot_orig_001.jpg & brownspot_rotated_001.jpg -> Brownspot_001).
    Zero-padding is normalized so _1 and _001 are compared consistently.
    """
    stem = Path(filename).stem
    match = re.search(r"_(\d+)$", stem)
    if match:
        num = str(int(match.group(1)))
        # Keep TUNGRO5 separate if its numbering (1..200) is an independent subset
        if stem.upper().startswith("TUNGRO5_"):
            return f"{class_name}_T5_{num}"
        return f"{class_name}_{num}"
    return f"{class_name}_{stem}"


def run_eda() -> None:
    """Run full EDA and save figures and JSON summary."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    corrupted = []

    classes = sorted([d.name for d in RAW_DIR.iterdir() if d.is_dir()])
    for cls in classes:
        cls_dir = RAW_DIR / cls
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file():
                continue
            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    width, height = img.size
                    mode = img.mode
                    dhash_val = str(imagehash.dhash(img))
                    phash_val = str(imagehash.phash(img))
                records.append(
                    {
                        "class": cls,
                        "filename": img_path.name,
                        "filepath": str(img_path.as_posix()),
                        "width": width,
                        "height": height,
                        "mode": mode,
                        "dhash": dhash_val,
                        "phash": phash_val,
                        "group_key": extract_group_key(cls, img_path.name),
                    }
                )
            except Exception as exc:
                corrupted.append({"filepath": str(img_path), "error": str(exc)})

    df = pd.DataFrame(records)
    print(f"Total valid images: {len(df)} | Corrupted: {len(corrupted)}")

    # 1. Class distribution (total images vs unique source groups)
    class_counts = df["class"].value_counts().reindex(classes)
    group_counts = df.groupby("class")["group_key"].nunique().reindex(classes)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = sns.color_palette("viridis", len(classes))

    bars1 = axes[0].bar(class_counts.index, class_counts.values, color=colors)
    axes[0].set_title("Total Images per Class (N = 5,932)")
    axes[0].set_ylabel("Image Count")
    axes[0].tick_params(axis="x", rotation=15)
    for bar in bars1:
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 25,
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    bars2 = axes[1].bar(group_counts.index, group_counts.values, color=colors)
    axes[1].set_title("Estimated Unique Source Leaf Groups per Class")
    axes[1].set_ylabel("Unique Group Count")
    axes[1].tick_params(axis="x", rotation=15)
    for bar in bars2:
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_class_distribution.png", dpi=150)
    plt.close()

    # 2. Resolution distribution
    df["resolution"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    res_summary = df.groupby(["class", "resolution"]).size().reset_index(name="count")

    plt.figure(figsize=(10, 5))
    sns.scatterplot(
        data=df,
        x="width",
        y="height",
        hue="class",
        style="class",
        alpha=0.7,
        s=60,
    )
    plt.title("Image Resolution Distribution by Class")
    plt.xlabel("Width (px)")
    plt.ylabel("Height (px)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_resolution_distribution.png", dpi=150)
    plt.close()

    # 3. Sample images per class (4 classes x 4 samples)
    fig, axes = plt.subplots(len(classes), 4, figsize=(12, 10))
    for row_idx, cls in enumerate(classes):
        samples = df[df["class"] == cls].iloc[:4]
        for col_idx, (_, row) in enumerate(samples.iterrows()):
            ax = axes[row_idx, col_idx]
            with Image.open(row["filepath"]) as img:
                ax.imshow(img)
            ax.set_title(f"{cls}\n{row['width']}x{row['height']}", fontsize=9)
            ax.axis("off")
    plt.suptitle("Sample Images from Each Rice Leaf Disease Class", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_sample_images.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Augmented group visual example (Data Leakage proof)
    blast_001 = df[df["group_key"] == "Blast_1"].sort_values("filename")
    if len(blast_001) >= 6:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        for ax, (_, row) in zip(axes.flat, blast_001.head(6).iterrows()):
            with Image.open(row["filepath"]) as img:
                ax.imshow(img)
            ax.set_title(row["filename"], fontsize=9)
            ax.axis("off")
        plt.suptitle(
            "Augmented Variants Sharing One Source Image (Group: Blast_1)",
            fontsize=13,
        )
        plt.tight_layout()
        plt.savefig(FIG_DIR / "eda_augmentation_group_example.png", dpi=150)
        plt.close()

    # 5. Exact duplicate dHash check across different classes or files
    dhash_counts = Counter(df["dhash"])
    exact_dhash_dups = sum(1 for v in dhash_counts.values() if v > 1)

    summary = {
        "total_images": int(len(df)),
        "corrupted_images": corrupted,
        "classes": classes,
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "unique_group_counts": {k: int(v) for k, v in group_counts.items()},
        "color_modes": df["mode"].value_counts().to_dict(),
        "top_resolutions": df["resolution"].value_counts().head(10).to_dict(),
        "resolution_by_class": res_summary.to_dict(orient="records"),
        "dhash_duplicate_buckets": int(exact_dhash_dups),
        "total_unique_dhashes": int(df["dhash"].nunique()),
    }

    with open(METRIC_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Class counts:", summary["class_counts"])
    print("Unique group counts:", summary["unique_group_counts"])
    print("Color modes:", summary["color_modes"])
    print("Top resolutions:", summary["top_resolutions"])
    print("Saved figures to outputs/figures/ and summary to outputs/metrics/eda_summary.json")


if __name__ == "__main__":
    run_eda()
