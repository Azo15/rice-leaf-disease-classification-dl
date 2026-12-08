"""Custom CNN architecture and train-only augmentation for Rice Leaf Disease."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def get_data_augmentation() -> keras.Sequential:
    """Create data augmentation pipeline applied ONLY to the training set."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
        ],
        name="train_augmentation",
    )


def build_optimizer(name: str, learning_rate: float) -> keras.optimizers.Optimizer:
    """Instantiate a Keras optimizer by name."""
    key = name.lower()
    if key == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if key == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    if key == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=learning_rate)
    raise ValueError(f"Unsupported optimizer: {name}")


def build_custom_cnn(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    base_filters: int = 32,
    kernel_size: int = 3,
    dense_units: int = 128,
    dropout_rate: float = 0.3,
    weight_decay: float = 1e-4,
    learning_rate: float = 1e-3,
    optimizer_name: str = "adam",
    use_augmentation: bool = True,
) -> keras.Model:
    """Build and compile the custom CNN architecture.

    Includes Conv2D, BatchNormalization, ReLU, MaxPooling2D blocks,
    GlobalAveragePooling2D, Dense, Dropout, and Softmax output.
    """
    reg = regularizers.l2(weight_decay) if weight_decay > 0 else None

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = inputs
    if use_augmentation:
        x = get_data_augmentation()(x)
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(x)

    # 4 Convolutional blocks with progressive filter doubling
    for block_idx, mult in enumerate([1, 2, 4, 8], start=1):
        filters = base_filters * mult
        x = layers.Conv2D(
            filters,
            kernel_size=kernel_size,
            padding="same",
            use_bias=False,
            kernel_regularizer=reg,
            name=f"conv_{block_idx}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{block_idx}")(x)
        x = layers.Activation("relu", name=f"relu_{block_idx}")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{block_idx}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=reg,
        name="fc_1",
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CustomRiceCNN")
    model.compile(
        optimizer=build_optimizer(optimizer_name, learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
