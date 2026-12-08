"""TensorFlow tf.data.Dataset loader for pre-split 224x224 Rice Leaf Disease images."""

from pathlib import Path

import tensorflow as tf


def load_datasets(
    splits_dir: str | Path = "data/splits",
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    seed: int = 42,
):
    """Load train, validation, and test tf.data.Datasets with prefetching."""
    splits_path = Path(splits_dir)
    common_args = {
        "image_size": image_size,
        "batch_size": batch_size,
        "label_mode": "categorical",
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        splits_path / "train", shuffle=True, seed=seed, **common_args
    )
    class_names = train_ds.class_names

    val_ds = tf.keras.utils.image_dataset_from_directory(
        splits_path / "val", shuffle=False, **common_args
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        splits_path / "test", shuffle=False, **common_args
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds, test_ds, class_names
