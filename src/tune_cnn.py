"""Optuna hyperparameter optimization for the Custom CNN model.

Optimizes 5 key hyperparameters strictly on Train + Validation sets (never Test):
- learning_rate: [0.0001, 0.001, 0.01]
- batch_size: [16, 32, 64]
- optimizer: [adam, sgd, rmsprop]
- dropout_rate: [0.2, 0.3, 0.5]
- dense_units: [64, 128, 256]
"""

import json
from pathlib import Path

import optuna
import tensorflow as tf

from src.data_loader import load_datasets
from src.models.custom_cnn import build_custom_cnn


def run_optuna_search(
    splits_dir: str | Path = "data/splits",
    n_trials: int = 12,
    trial_epochs: int = 15,
    storage_url: str | None = None,
    study_name: str = "custom_cnn_rice_optuna",
    out_path: str | Path = "outputs/metrics/optuna_best_params.json",
) -> optuna.Study:
    """Run (or resume) an Optuna study minimizing validation loss."""

    def objective(trial: optuna.Trial) -> float:
        tf.keras.backend.clear_session()

        lr = trial.suggest_categorical("learning_rate", [1e-4, 1e-3, 1e-2])
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        optimizer_name = trial.suggest_categorical("optimizer", ["adam", "sgd", "rmsprop"])
        dropout_rate = trial.suggest_categorical("dropout_rate", [0.2, 0.3, 0.5])
        dense_units = trial.suggest_categorical("dense_units", [64, 128, 256])

        train_ds, val_ds, _, class_names = load_datasets(
            splits_dir=splits_dir,
            image_size=(224, 224),
            batch_size=batch_size,
        )

        model = build_custom_cnn(
            input_shape=(224, 224, 3),
            num_classes=len(class_names),
            dense_units=dense_units,
            dropout_rate=dropout_rate,
            learning_rate=lr,
            optimizer_name=optimizer_name,
            use_augmentation=True,
        )

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=0
        )

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=trial_epochs,
            callbacks=[early_stop],
            verbose=0,
        )

        best_val_loss = float(min(history.history["val_loss"]))
        best_val_acc = float(max(history.history["val_accuracy"]))
        trial.set_user_attr("best_val_accuracy", best_val_acc)
        print(
            f"[Trial {trial.number}] val_loss={best_val_loss:.4f} | "
            f"val_acc={best_val_acc:.4f} | params={trial.params}"
        )
        return best_val_loss

    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        storage=storage_url,
        load_if_exists=True,
    )
    remaining = max(0, n_trials - len(study.trials))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "best_val_loss": float(study.best_value),
        "best_val_accuracy": float(study.best_trial.user_attrs.get("best_val_accuracy", 0.0)),
        "best_params": study.best_params,
        "n_trials_completed": len(study.trials),
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nBest Optuna Trial:", summary)
    return study
