"""Interactive Streamlit Web Application for Rice Leaf Disease Classification.

Run from project root:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

# Ensure project root is on sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import DISEASE_INFO, load_trained_model, predict_with_gradcam

st.set_page_config(
    page_title="Rice Leaf Disease Classifier | GRP.26",
    page_icon="🌾",
    layout="wide",
)

MODEL_OPTIONS = {
    "ResNet50 (Transfer Learning) — En İyi (%84.05 Acc / 0.9719 AUC)": {
        "path": PROJECT_ROOT / "models" / "tl_resnet50.keras",
        "key": "tl_resnet50",
    },
    "Tuned Custom CNN (Optuna) — (%81.67 Acc / 0.9335 AUC)": {
        "path": PROJECT_ROOT / "models" / "tuned_custom_cnn.keras",
        "key": "tuned_custom_cnn",
    },
}

SAMPLE_DIR = PROJECT_ROOT / "app" / "sample_images"
OUTPUT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"


@st.cache_resource
def get_model(model_path: str):
    """Cache loaded Keras model across Streamlit reruns."""
    return load_trained_model(model_path)


def main() -> None:
    st.title("🌾 Pirinç Yaprağı Hastalık Teşhisi ve Açıklanabilir Yapay Zeka (Grad-CAM)")
    st.caption("YAZ20411 Derin Öğrenme Dönem Projesi — Grup GRP.26 (DATASET-3: Rice Leaf Disease)")

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Model Ayarları")
        available_labels = [
            label for label, cfg in MODEL_OPTIONS.items() if cfg["path"].exists()
        ]
        if not available_labels:
            st.error(
                "models/ klasöründe eğitilmiş .keras dosyası bulunamadı. "
                "Lütfen tl_resnet50.keras veya tuned_custom_cnn.keras dosyasını models/ içine ekleyin."
            )
            st.stop()

        selected_label = st.selectbox("Aktif Model", available_labels)
        selected_cfg = MODEL_OPTIONS[selected_label]
        gradcam_alpha = st.slider(
            "Grad-CAM Isı Haritası Opaklığı",
            min_value=0.15,
            max_value=0.75,
            value=0.40,
            step=0.05,
        )

        st.divider()
        st.markdown(
            "**Desteklenen 4 Sınıf:**\n"
            "- `Bacterialblight`\n"
            "- `Blast`\n"
            "- `Brownspot`\n"
            "- `Tungro`"
        )

    model = get_model(str(selected_cfg["path"]))

    tab_diag, tab_bench = st.tabs(
        ["🔍 Hastalık Teşhisi & Grad-CAM", "📊 6 Model Karşılaştırması"]
    )

    with tab_diag:
        input_mode = st.radio(
            "Görüntü Kaynağı",
            ["Test Setinden Hazır Örnek Seç", "Kendi Fotoğrafını Yükle"],
            horizontal=True,
        )

        pil_img = None
        image_caption = ""

        if input_mode == "Kendi Fotoğrafını Yükle":
            uploaded = st.file_uploader(
                "Pirinç yaprağı görüntüsü yükleyin (JPG / PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                pil_img = Image.open(uploaded)
                image_caption = f"Yüklenen dosya: {uploaded.name}"
        else:
            sample_files = sorted(SAMPLE_DIR.glob("*.jpg"))
            if sample_files:
                sample_map = {f.stem.replace("_sample", ""): f for f in sample_files}
                chosen_sample = st.selectbox(
                    "Örnek Test Görüntüsü Seçin (Gerçek sınıf etiketiyle)",
                    list(sample_map.keys()),
                )
                pil_img = Image.open(sample_map[chosen_sample])
                image_caption = f"Test örneği (Gerçek sınıf: {chosen_sample})"

        if pil_img is None:
            st.info("Tahmin ve Grad-CAM analizi için yukarıdan bir yaprak görüntüsü seçin veya yükleyin.")
        else:
            with st.spinner("Model analiz ediyor ve Grad-CAM ısı haritası üretiliyor..."):
                result = predict_with_gradcam(model, pil_img, alpha=gradcam_alpha)

            pred_cls = result["predicted_class"]
            conf = result["confidence"]
            info = DISEASE_INFO[pred_cls]

            col1, col2, col3 = st.columns([1, 1, 1.3])
            with col1:
                st.subheader("Giriş Görüntüsü (224×224)")
                st.image(result["resized_image"], caption=image_caption, width="stretch")

            with col2:
                st.subheader("Grad-CAM Odak Haritası")
                st.image(
                    result["gradcam_overlay"],
                    caption="Kırmızı/sarı bölgeler modelin karar verirken odaklandığı alanlardır",
                    width="stretch",
                )

            with col3:
                st.subheader("Teşhis Sonucu")
                st.metric(
                    label="Tahmin Edilen Hastalık",
                    value=pred_cls,
                    delta=f"Güven: %{conf * 100:.2f}",
                )
                prob_df = (
                    pd.DataFrame(
                        {
                            "Hastalık Sınıfı": list(result["probabilities"].keys()),
                            "Olasılık (%)": [v * 100 for v in result["probabilities"].values()],
                        }
                    )
                    .set_index("Hastalık Sınıfı")
                    .sort_values("Olasılık (%)", ascending=False)
                )
                st.bar_chart(prob_df)

            st.divider()
            st.subheader(f"📋 {info['tr_name']}")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.markdown(f"**Etken:**\n{info['cause']}")
            with ic2:
                st.markdown(f"**Belirtiler:**\n{info['symptoms']}")
            with ic3:
                st.markdown(f"**Önerilen Önlem:**\n{info['action']}")

    with tab_bench:
        st.subheader("Tüm Modellerin Test Seti Performansı (N = 1,304 — %0 Veri Sızıntısı)")
        comp_csv = OUTPUT_METRIC_DIR / "model_comparison.csv"
        if comp_csv.exists():
            st.dataframe(pd.read_csv(comp_csv), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        m_fig = OUTPUT_FIG_DIR / "model_comparison_metrics.png"
        f1_fig = OUTPUT_FIG_DIR / "model_comparison_per_class_f1.png"
        if m_fig.exists():
            with c1:
                st.image(str(m_fig), caption="Genel Metrik Karşılaştırması", width="stretch")
        if f1_fig.exists():
            with c2:
                st.image(str(f1_fig), caption="Sınıf Bazlı F1-Score Isı Haritası", width="stretch")

        st.subheader(f"Seçili Modelin Detaylı Grafikleri ({selected_cfg['key']})")
        g1, g2, g3 = st.columns(3)
        for col, suffix, title in [
            (g1, "training_curves.png", "Eğitim/Doğrulama Eğrileri"),
            (g2, "confusion_matrix.png", "Confusion Matrix"),
            (g3, "roc_curve.png", "ROC Eğrisi"),
        ]:
            fig_path = OUTPUT_FIG_DIR / f"{selected_cfg['key']}_{suffix}"
            if fig_path.exists():
                with col:
                    st.image(str(fig_path), caption=title, width="stretch")


if __name__ == "__main__":
    main()
