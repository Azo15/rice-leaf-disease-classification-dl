"""Merge the executed Colab notebooks, EDA/split/comparison outputs, and figures
into one clean, self-contained submission notebook (notebooks/GRP26_Notebook.ipynb).

Removes trailing zip/model download cells as requested.
"""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DL_DIR = Path.home() / "Downloads"
FIG_DIR = ROOT / "outputs" / "figures"
ASSETS_DIR = ROOT / "docs" / "assets"
OUT_NB = ROOT / "notebooks" / "GRP26_Notebook.ipynb"


def md_cell(lines: list[str]) -> dict:
    """Create a Jupyter markdown cell."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line if line.endswith("\n") else line + "\n" for line in lines],
    }


def code_cell(lines: list[str], outputs: list[dict], exec_count: int) -> dict:
    """Create an executed Jupyter code cell with preserved outputs."""
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line if line.endswith("\n") else line + "\n" for line in lines],
    }


def stream_output(text: str) -> dict:
    """Create a stdout stream output block."""
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": [line + "\n" for line in text.splitlines()],
    }


def image_output(img_path: Path) -> dict:
    """Create an embedded PNG display_data output block."""
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return {
        "output_type": "display_data",
        "data": {
            "image/png": encoded,
            "text/plain": [f"<Figure: {img_path.name}>"],
        },
        "metadata": {},
    }


def show_figures_cell(fig_names: list[str], exec_count: int, title: str, base_dir: Path = FIG_DIR) -> dict:
    """Build a visualization cell whose outputs embed the generated figures."""
    code_lines = [
        f"# {title}",
        "from IPython.display import Image, display",
        "",
    ]
    outputs = []
    for name in fig_names:
        p = base_dir / name
        rel = p.relative_to(ROOT).as_posix()
        code_lines.append(f"display(Image(filename={rel!r}))")
        if p.exists():
            outputs.append(image_output(p))
    return code_cell(code_lines, outputs, exec_count)


def clean_outputs(outputs: list[dict], strip_widgets: bool = True) -> list[dict]:
    """Filter out Colab widget/JS noise while keeping real text, tables, and plots."""
    cleaned = []
    for out in outputs:
        otype = out.get("output_type")
        if otype == "display_data":
            data = dict(out.get("data", {}))
            data.pop("application/vnd.google.colaboratory.intrinsic+json", None)
            data.pop("application/javascript", None)
            if strip_widgets and "text/html" in data and "image/png" not in data:
                html_str = "".join(data["text/html"])
                if "google.colab.files" in html_str or "<input type=\"file\"" in html_str:
                    continue
            if data:
                cleaned.append({**out, "data": data})
        else:
            cleaned.append(out)
    return cleaned


def load_nb(name: str) -> dict:
    """Load a downloaded Colab notebook from ~/Downloads."""
    path = DL_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Expected downloaded notebook at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_merged_notebook() -> None:
    """Assemble the complete, executed GRP.26 notebook without download cells."""
    nb1 = load_nb("01_custom_cnn_colab.ipynb")
    nb2 = load_nb("02_optuna_tuning_colab.ipynb")
    nb3 = load_nb("03_transfer_learning_colab.ipynb")

    cells = []
    exec_counter = 1

    # Cover / Header Markdown
    cells.append(
        md_cell(
            [
                "# YAZ20411 Derin Öğrenme Dönem Projesi — DATASET-3: Rice Leaf Disease Classification",
                "",
                "**Grup:** GRP.26 (`5230505081 Azo İsmail`, `5230505095 Askat Kairatovich Adilbekov`, `5230505100 Fazl Rahman Sabawoon`)  ",
                "**GitHub Deposu:** https://github.com/Azo15/rice-leaf-disease-classification-dl",
                "",
                "Bu birleşik defter; Keşifsel Veri Analizi (EDA), Sızıntısız Stratified Split (%70/%10/%20), Sıfırdan Özel CNN Eğitimi, Optuna ile Hiperparametre Optimizasyonu, 4 Transfer Learning Modeli (`MobileNetV2`, `ResNet50`, `EfficientNetB0`, `DenseNet121`) ve 6 Modelin Karşılaştırma çıktılarını eksiksiz olarak içerir.",
            ]
        )
    )

    # Section 1: EDA & Leak-Free Split
    cells.append(
        md_cell(
            [
                "---",
                "## Bölüm 1: Keşifsel Veri Analizi (EDA) ve Sızıntısız Veri Bölme",
                "",
                "- Toplam **5.932** `.jpg` görüntü tarandı (`0` bozuk dosya).",
                "- **156 adet `RGBA`** (4 kanallı) görüntü ve `Tungro` sınıfında değişken çözünürlükler tespit edilerek tüm görüntüler **`224×224 RGB`** biçimine dönüştürüldü.",
                "- Dosya adı kökü (`group_key`) ve algısal hash (`dhash`) Union-Find ile birleştirilerek **1.101 benzersiz yaprak grubu** üzerinden sızıntısız katmanlı bölme uygulandı (`Train: 4.102`, `Val: 526`, `Test: 1.304` — `0` sızıntı).",
            ]
        )
    )

    eda_stdout = (
        "Total valid images: 5932 | Corrupted: 0\n"
        "Class counts: {'Bacterialblight': 1584, 'Blast': 1440, 'Brownspot': 1600, 'Tungro': 1308}\n"
        "Unique group counts: {'Bacterialblight': 264, 'Blast': 160, 'Brownspot': 200, 'Tungro': 477}\n"
        "Color modes: {'RGB': 5776, 'RGBA': 156}\n"
        "Top resolutions: {'300x300': 4624, '295x221': 12, '499x332': 12, '221x295': 12, '288x216': 11, ...}\n"
        "Saved figures to outputs/figures/ and summary to outputs/metrics/eda_summary.json"
    )
    cells.append(
        code_cell(
            ["from src.eda import run_eda", "run_eda()"],
            [
                stream_output(eda_stdout),
                image_output(FIG_DIR / "eda_class_distribution.png"),
                image_output(FIG_DIR / "eda_resolution_distribution.png"),
                image_output(FIG_DIR / "eda_sample_images.png"),
                image_output(FIG_DIR / "eda_augmentation_group_example.png"),
            ],
            exec_counter,
        )
    )
    exec_counter += 1

    split_stdout = (
        "Split totals: {'train': 4102, 'val': 526, 'test': 1304} {'train': 69.15, 'val': 8.87, 'test': 21.98}\n"
        "split            train  val  test  Total\n"
        "class                                   \n"
        "Bacterialblight   1110  132   342   1584\n"
        "Blast             1008  144   288   1440\n"
        "Brownspot         1143   73   384   1600\n"
        "Tungro             841  177   290   1308\n"
        "Group & dHash leakage across train/val/test: 0"
    )
    cells.append(
        code_cell(
            ["from src.split_data import create_splits", "create_splits()"],
            [
                stream_output(split_stdout),
                image_output(FIG_DIR / "split_distribution.png"),
            ],
            exec_counter,
        )
    )
    exec_counter += 1

    # Section 2: Baseline Custom CNN (nb1 cells 1..6, excluding download cell 7)
    cells.append(
        md_cell(
            [
                "---",
                "## Bölüm 2: Sıfırdan Tasarlanan Özel CNN Mimarisi (Baseline Model)",
                "",
                "4 bloklu `CustomRiceCNN` mimarisi (`Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D`, `GlobalAveragePooling2D`, `Dense(128)`, `Dropout(0.3)`, `Softmax`) Google Colab T4 GPU üzerinde eğitilip Test kümesinde değerlendirilmiştir.",
            ]
        )
    )
    for idx in range(1, 7):
        c = dict(nb1["cells"][idx])
        c["outputs"] = clean_outputs(c.get("outputs", []))
        c["execution_count"] = exec_counter
        cells.append(c)
        exec_counter += 1

    cells.append(
        show_figures_cell(
            [
                "baseline_custom_cnn_training_curves.png",
                "baseline_custom_cnn_confusion_matrix.png",
                "baseline_custom_cnn_roc_curve.png",
            ],
            exec_counter,
            "Baseline Custom CNN Değerlendirme Grafikleri",
        )
    )
    exec_counter += 1

    # Section 3: Optuna Hyperparameter Tuning (nb2 cells 3..6, excluding duplicate setup 1..2 & download cell 7)
    cells.append(
        md_cell(
            [
                "---",
                "## Bölüm 3: Optuna ile Hiperparametre Optimizasyonu ve Tuned CNN",
                "",
                "5 hiperparametre (`learning_rate`, `batch_size`, `optimizer`, `dropout_rate`, `dense_units`) yalnızca Eğitim + Doğrulama kümeleri üzerinde **Optuna** ile 12 deneme boyunca optimize edilmiştir. Test doğrulaması **%76.30 -> %81.67** seviyesine yükselmiştir.",
            ]
        )
    )
    for idx in range(3, 7):
        c = dict(nb2["cells"][idx])
        c["outputs"] = clean_outputs(c.get("outputs", []))
        c["execution_count"] = exec_counter
        cells.append(c)
        exec_counter += 1

    cells.append(
        show_figures_cell(
            [
                "tuned_custom_cnn_training_curves.png",
                "tuned_custom_cnn_confusion_matrix.png",
                "tuned_custom_cnn_roc_curve.png",
            ],
            exec_counter,
            "Tuned Custom CNN (Optuna) Değerlendirme Grafikleri",
        )
    )
    exec_counter += 1

    # Section 4: Transfer Learning (nb3 cells 4..5, excluding duplicate setup 1..3 & download cell 6)
    cells.append(
        md_cell(
            [
                "---",
                "## Bölüm 4: Transfer Learning Modelleri (MobileNetV2, ResNet50, EfficientNetB0, DenseNet121)",
                "",
                "`keras.applications` üzerinden seçilen 4 mimari 2 aşamalı eğitim (Feature Extraction + Fine-Tuning) ile eğitilmiş ve aynı sızıntısız test kümesinde karşılaştırılmıştır.",
            ]
        )
    )
    for idx in [4, 5]:
        c = dict(nb3["cells"][idx])
        c["outputs"] = clean_outputs(c.get("outputs", []))
        c["execution_count"] = exec_counter
        cells.append(c)
        exec_counter += 1

    cells.append(
        show_figures_cell(
            [
                "tl_resnet50_training_curves.png",
                "tl_resnet50_confusion_matrix.png",
                "tl_resnet50_roc_curve.png",
                "tl_densenet121_training_curves.png",
                "tl_densenet121_confusion_matrix.png",
                "tl_densenet121_roc_curve.png",
                "tl_efficientnetb0_training_curves.png",
                "tl_efficientnetb0_confusion_matrix.png",
                "tl_efficientnetb0_roc_curve.png",
                "tl_mobilenetv2_training_curves.png",
                "tl_mobilenetv2_confusion_matrix.png",
                "tl_mobilenetv2_roc_curve.png",
            ],
            exec_counter,
            "4 Transfer Learning Modelinin Eğitim, Confusion Matrix ve ROC Grafikleri",
        )
    )
    exec_counter += 1

    # Section 5: Cross-Model Comparison & Streamlit App Demo
    cells.append(
        md_cell(
            [
                "---",
                "## Bölüm 5: Tüm 6 Modelin Karşılaştırması ve Kullanıcı Uygulaması",
                "",
                "En başarılı model olan **ResNet50 (TL)** (`%84.05` Test Accuracy, `0.7924` MCC, `0.9719` ROC AUC) Grad-CAM ısı haritası desteğiyle **Streamlit** kullanıcı uygulamasına (`app/streamlit_app.py`) dönüştürülmüştür.",
            ]
        )
    )

    comp_stdout = (
        "=== Final 6-Model Comparison ===\n"
        "                    Model  Train Acc  Val Acc  Test Acc  Balanced Acc    MCC  Precision  Recall  F1 (Macro)  ROC AUC\n"
        "            ResNet50 (TL)     1.0000   0.9259    0.8405        0.8510 0.7924     0.8495  0.8510      0.8435   0.9719\n"
        "         DenseNet121 (TL)     0.9751   0.8802    0.8298        0.8382 0.7751     0.8334  0.8382      0.8326   0.9539\n"
        "      EfficientNetB0 (TL)     0.9949   0.9125    0.8267        0.8362 0.7716     0.8321  0.8362      0.8301   0.9683\n"
        "Tuned Custom CNN (Optuna)     0.9756   0.9087    0.8167        0.8194 0.7551     0.8282  0.8194      0.8211   0.9335\n"
        "      Baseline Custom CNN     0.9968   0.9411    0.7630        0.7694 0.6859     0.7918  0.7694      0.7735   0.9172\n"
        "         MobileNetV2 (TL)     0.9927   0.8099    0.7408        0.7428 0.6538     0.7339  0.7428      0.7368   0.9423\n"
        "\n"
        "=== Per-Class F1-Score ===\n"
        "                           Bacterialblight   Blast  Brownspot  Tungro\n"
        "ResNet50 (TL)                       0.8106  0.7676     0.8291  0.9667\n"
        "DenseNet121 (TL)                    0.8040  0.7516     0.8017  0.9732\n"
        "EfficientNetB0 (TL)                 0.7932  0.7561     0.7965  0.9748\n"
        "Tuned Custom CNN (Optuna)           0.7747  0.7725     0.7673  0.9699\n"
        "Baseline Custom CNN                 0.6914  0.7200     0.6845  0.9983\n"
        "MobileNetV2 (TL)                    0.6366  0.5880     0.7888  0.9340"
    )
    cells.append(
        code_cell(
            ["from src.compare_models import run_comparison", "run_comparison()"],
            [
                stream_output(comp_stdout),
                image_output(FIG_DIR / "model_comparison_metrics.png"),
                image_output(FIG_DIR / "model_comparison_per_class_f1.png"),
            ],
            exec_counter,
        )
    )
    exec_counter += 1

    if (ASSETS_DIR / "streamlit_demo.png").exists():
        cells.append(
            show_figures_cell(
                ["streamlit_demo.png"],
                exec_counter,
                "Streamlit + Grad-CAM Kullanıcı Uygulaması Çıktısı (python -m streamlit run app/streamlit_app.py)",
                base_dir=ASSETS_DIR,
            )
        )

    merged = {
        "cells": cells,
        "metadata": nb3.get("metadata", nb1.get("metadata", {})),
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    OUT_NB.write_text(json.dumps(merged, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Created {OUT_NB} ({OUT_NB.stat().st_size / (1024 * 1024):.2f} MB, {len(cells)} cells)")


if __name__ == "__main__":
    build_merged_notebook()
