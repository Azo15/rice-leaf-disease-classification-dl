"""Model loading, prediction, and Grad-CAM explainability utilities."""

from pathlib import Path

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

# Ensure custom BackbonePreprocess layer is registered before load_model
import src.models.transfer_learning  # noqa: F401

CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
TARGET_SIZE = (224, 224)

DISEASE_INFO = {
    "Bacterialblight": {
        "tr_name": "Bakteriyel Yaprak Yanıklığı (Bacterial Blight)",
        "cause": "Xanthomonas oryzae pv. oryzae bakterisi",
        "symptoms": "Yaprak kenarlarından başlayan su emmiş sarımsı-beyaz çizgiler zamanla kuruyup saman rengine döner.",
        "action": "Dayanıklı pirinç çeşitleri tercih edilmeli, aşırı azotlu gübrelemeden kaçınılmalı ve tarla drenajı düzenlenmelidir.",
    },
    "Blast": {
        "tr_name": "Pirinç Yanıklığı (Rice Blast)",
        "cause": "Magnaporthe oryzae mantarı",
        "symptoms": "Yapraklarda ortası gri-beyaz, kenarları koyu kahverengi mekik/elmas şeklinde karakteristik lekeler görülür.",
        "action": "Uygun fungisit uygulaması yapılmalı, sık ekimden kaçınılarak hava sirkülasyonu artırılmalıdır.",
    },
    "Brownspot": {
        "tr_name": "Kahverengi Leke Hastalığı (Brown Spot)",
        "cause": "Bipolaris oryzae mantarı",
        "symptoms": "Yaprak yüzeyinde çok sayıda oval veya dairesel koyu kahverengi lekeler oluşur, çevreleri sarı haleli olabilir.",
        "action": "Toprak potasyum/azot dengesi düzeltilmeli, tohum ilaçlaması ve dengeli sulama uygulanmalıdır.",
    },
    "Tungro": {
        "tr_name": "Pirinç Tungro Virüsü (Tungro)",
        "cause": "RTBV + RTSV virüsleri (yeşil yaprak pireleri ile taşınır)",
        "symptoms": "Yapraklarda sarı-turuncu renk değişimi, beneklenme ve bitkide belirgin bodurlaşma görülür.",
        "action": "Taşıyıcı vektör böceklerle (yaprak piresi) mücadele edilmeli, hastalıklı bitkiler erken dönemde uzaklaştırılmalıdır.",
    },
}


def preprocess_pil_image(pil_img: Image.Image) -> np.ndarray:
    """Convert any PIL image (including RGBA/grayscale) to (1, 224, 224, 3) float32 array."""
    rgb = pil_img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def load_trained_model(model_path: str | Path) -> tf.keras.Model:
    """Load a saved .keras model with custom layers registered."""
    return tf.keras.models.load_model(str(model_path), compile=False)


def predict_with_gradcam(
    model: tf.keras.Model,
    pil_img: Image.Image,
    alpha: float = 0.40,
) -> dict:
    """Predict disease probabilities and generate a Grad-CAM heatmap overlay."""
    img_batch = preprocess_pil_image(pil_img)
    img_tensor = tf.convert_to_tensor(img_batch)

    # Check if this is a Transfer Learning model with a nested backbone (e.g. resnet50)
    layer_names = [layer.name for layer in model.layers]
    if "resnet50" in layer_names:
        prep_layer = model.get_layer("resnet50_preprocess")
        backbone = model.get_layer("resnet50")
        gap_layer = model.get_layer("gap")
        out_layer = model.get_layer("output")

        last_conv_layer = backbone.get_layer("conv5_block3_out")
        backbone_extractor = tf.keras.Model(
            inputs=backbone.input,
            outputs=[last_conv_layer.output, backbone.output],
        )

        with tf.GradientTape() as tape:
            preprocessed = prep_layer(img_tensor)
            conv_outputs, backbone_out = backbone_extractor(preprocessed, training=False)
            tape.watch(conv_outputs)
            x = gap_layer(backbone_out)
            preds = out_layer(x)
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
    else:
        # Custom CNN: flat sequential-like graph ending at relu_4 before gap
        last_conv_layer = model.get_layer("relu_4")
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[last_conv_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = (heatmap / (max_val + 1e-8)).numpy()

    # Build RGB heatmap overlay resized to 224x224
    base_rgb = pil_img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    jet = matplotlib.colormaps["jet"]
    colored_hm = (jet(heatmap)[:, :, :3] * 255).astype(np.uint8)
    hm_img = Image.fromarray(colored_hm).resize(TARGET_SIZE, Image.Resampling.BILINEAR)

    overlay_arr = (
        (1.0 - alpha) * np.asarray(base_rgb, dtype=np.float32)
        + alpha * np.asarray(hm_img, dtype=np.float32)
    ).clip(0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_arr)

    probs = preds[0].numpy()
    idx = int(np.argmax(probs))
    return {
        "predicted_class": CLASS_NAMES[idx],
        "confidence": float(probs[idx]),
        "probabilities": {cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)},
        "resized_image": base_rgb,
        "gradcam_overlay": overlay_img,
    }
