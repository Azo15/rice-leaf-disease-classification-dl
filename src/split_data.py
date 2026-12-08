"""Leak-free stratified train/val/test splitting and 224x224 RGB preprocessing.

Implements all 5 splitting rules from proje_dokuman.pdf:
1. Stratified split (70% Train / 10% Val / 20% Test).
2. Group-aware splitting by source leaf group_key AND perceptual dhash so no
   augmented variants of the same leaf leak across splits.
3. Converts all images (including 156 RGBA images) to RGB and resizes to 224x224.
4. No random augmentation applied here (augmentation happens only on Train at training time).
"""

import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split

from src.eda import extract_group_key

RAW_DIR = Path("data/raw")
SPLIT_DIR = Path("data/splits")
SPLITS_CSV = Path("data/splits.csv")
FIG_DIR = Path("outputs/figures")
METRIC_DIR = Path("outputs/metrics")
COLAB_ZIP = Path("data/rice_splits_224.zip")

TARGET_SIZE = (224, 224)
RANDOM_STATE = 42


def merge_groups_by_dhash(df: pd.DataFrame) -> pd.DataFrame:
    """Merge group_keys that share an identical dhash using union-find."""
    parent = {g: g for g in df["group_key"].unique()}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    dhash_to_groups = defaultdict(list)
    for _, row in df.iterrows():
        dhash_to_groups[row["dhash"]].append(row["group_key"])

    for groups in dhash_to_groups.values():
        first = groups[0]
        for g in groups[1:]:
            union(first, g)

    df = df.copy()
    df["final_group"] = df["group_key"].map(find)
    return df


def create_splits() -> None:
    """Scan raw images, perform leak-free 70/10/20 split, resize to 224x224 RGB, and export."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    classes = sorted([d.name for d in RAW_DIR.iterdir() if d.is_dir()])
    for cls in classes:
        for img_path in sorted((RAW_DIR / cls).iterdir()):
            if not img_path.is_file():
                continue
            with Image.open(img_path) as img:
                dhash_val = str(imagehash.dhash(img))
            records.append(
                {
                    "class": cls,
                    "filename": img_path.name,
                    "raw_path": str(img_path.as_posix()),
                    "group_key": extract_group_key(cls, img_path.name),
                    "dhash": dhash_val,
                }
            )

    df = pd.DataFrame(records)
    df = merge_groups_by_dhash(df)

    # Split unique final_groups per class into 70% train / 10% val / 20% test
    group_to_split = {}
    for cls in classes:
        cls_groups = sorted(df[df["class"] == cls]["final_group"].unique())
        train_g, temp_g = train_test_split(
            cls_groups, test_size=0.30, random_state=RANDOM_STATE
        )
        # 10% / 30% = 1/3 for val, 2/3 for test -> 10% val, 20% test overall
        val_g, test_g = train_test_split(
            temp_g, test_size=2 / 3, random_state=RANDOM_STATE
        )
        for g in train_g:
            group_to_split[g] = "train"
        for g in val_g:
            group_to_split[g] = "val"
        for g in test_g:
            group_to_split[g] = "test"

    df["split"] = df["final_group"].map(group_to_split)

    # Strict zero-leakage assertions
    splits = ["train", "val", "test"]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            g1 = set(df[df["split"] == s1]["final_group"])
            g2 = set(df[df["split"] == s2]["final_group"])
            h1 = set(df[df["split"] == s1]["dhash"])
            h2 = set(df[df["split"] == s2]["dhash"])
            assert len(g1 & g2) == 0, f"Group leakage between {s1} and {s2}!"
            assert len(h1 & h2) == 0, f"dHash leakage between {s1} and {s2}!"

    # Rebuild data/splits/{train,val,test}/{class} with 224x224 RGB images
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)
    for s in splits:
        for cls in classes:
            (SPLIT_DIR / s / cls).mkdir(parents=True, exist_ok=True)

    rel_paths = []
    for _, row in df.iterrows():
        dst = SPLIT_DIR / row["split"] / row["class"] / f"{Path(row['filename']).stem}.jpg"
        with Image.open(row["raw_path"]) as img:
            rgb_img = img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            rgb_img.save(dst, format="JPEG", quality=95)
        rel_paths.append(str(dst.as_posix()))

    df["split_path"] = rel_paths
    df[["split", "class", "filename", "final_group", "dhash", "split_path"]].to_csv(
        SPLITS_CSV, index=False
    )

    # Create Colab-ready zip archive (excluded from git by *.zip in .gitignore)
    with zipfile.ZipFile(COLAB_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(SPLIT_DIR.rglob("*.jpg")):
            zf.write(p, arcname=p.relative_to(SPLIT_DIR).as_posix())

    # Summary table & plot
    counts = pd.crosstab(df["class"], df["split"])[splits]
    counts["Total"] = counts.sum(axis=1)
    summary = {
        "total_images": int(len(df)),
        "target_size": list(TARGET_SIZE),
        "split_totals": {s: int((df["split"] == s).sum()) for s in splits},
        "split_ratios": {
            s: round(float((df["split"] == s).mean() * 100), 2) for s in splits
        },
        "per_class_counts": counts.to_dict(orient="index"),
        "group_leakage_count": 0,
        "dhash_leakage_count": 0,
    }
    with open(METRIC_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    ax = counts[splits].plot(kind="bar", figsize=(10, 5), colormap="viridis")
    plt.title("Leak-Free Stratified Split Distribution (70% Train / 10% Val / 20% Test)")
    plt.ylabel("Image Count")
    plt.xlabel("Disease Class")
    plt.xticks(rotation=15)
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "split_distribution.png", dpi=150)
    plt.close()

    print("Split totals:", summary["split_totals"], summary["split_ratios"])
    print(counts)
    print(f"Colab archive ready at: {COLAB_ZIP}")


if __name__ == "__main__":
    create_splits()
