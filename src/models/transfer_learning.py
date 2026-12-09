"""Transfer Learning model builders using Keras Applications.

Supports the 4 selected backbones:
- MobileNetV2
- ResNet50
- EfficientNetB0
- DenseNet121
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.models.custom_cnn import get_data_augmentation

BACKBONE_REGISTRY = {
    "MobileNetV2": (
        keras.applications.MobileNetV2,
        keras.applications.mobilenet_v2.preprocess_input,
    ),
    "ResNet50": (
        keras.applications.ResNet50,
        keras.applications.resnet50.preprocess_input,
    ),
    "EfficientNetB0": (
        keras.applications.EfficientNetB0,
        keras.applications.efficientnet.preprocess_input,
    ),
    "DenseNet121": (
        keras.applications.DenseNet121,
        keras.applications.densenet.preprocess_input,
    ),
}


_register_serializable = (
    keras.saving.register_keras_serializable
    if hasattr(keras, "saving")
    else keras.utils.register_keras_serializable
)


@_register_serializable(package="RiceDL")
class BackbonePreprocess(layers.Layer):
    """Serializable preprocessing layer wrapping keras.applications preprocess_input."""

    def __init__(self, backbone_name: str, **kwargs):
        super().__init__(**kwargs)
        if backbone_name not in BACKBONE_REGISTRY:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        self.backbone_name = backbone_name
        self._preprocess_fn = BACKBONE_REGISTRY[backbone_name][1]

    def call(self, inputs):
        return self._preprocess_fn(tf.cast(inputs, tf.float32))

    def get_config(self):
        config = super().get_config()
        config.update({"backbone_name": self.backbone_name})
        return config


def build_transfer_model(
    backbone_name: str,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
    use_augmentation: bool = True,
) -> tuple[keras.Model, keras.Model]:
    """Build a Transfer Learning classifier with frozen ImageNet backbone.

    Returns (full_model, base_model) so fine-tuning can unfreeze top layers later.
    """
    if backbone_name not in BACKBONE_REGISTRY:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. Choose from {list(BACKBONE_REGISTRY)}"
        )

    app_cls, _ = BACKBONE_REGISTRY[backbone_name]
    base_model = app_cls(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = inputs
    if use_augmentation:
        x = get_data_augmentation()(x)
    x = BackbonePreprocess(backbone_name, name=f"{backbone_name.lower()}_preprocess")(x)
    # Keep BatchNorm in inference mode while backbone is frozen
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"TL_{backbone_name}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_finetuning(
    model: keras.Model,
    base_model: keras.Model,
    unfreeze_last_n: int = 30,
    learning_rate: float = 1e-5,
) -> keras.Model:
    """Unfreeze the top layers of the backbone (keeping BatchNorm frozen) for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_last_n]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_last_n:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
