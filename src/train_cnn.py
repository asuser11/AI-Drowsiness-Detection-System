"""Train the 24x24 Grayscale CNN model for Open vs. Closed eye classification (v3 Pipeline).

Expected dataset directory layout (e.g., Kaggle / MRL Eye Dataset):
    data/eyes/
        Closed/
            img_001.png
            ...
        Open/
            img_001.png
            ...

Features:
  - Embedded `layers.Rescaling(1.0 / 255.0)` inside layer 0 so training and desktop
    inference share single-step pixel normalization.
  - Optional training-only photometric/flip augmentation (`--augment`) to harden against
    glasses glare and low-light variations.
  - Adaptive learning-rate decay (`ReduceLROnPlateau`) + `EarlyStopping(patience=4)`.
  - Honest evaluation output (`classification_report`, `confusion_matrix`) + optional
    TFLite edge export (`--export_tflite`) & JSON metrics artifact (`--metrics_out`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional


def build_cnn_model(input_shape=(24, 24, 1), num_classes: int = 2, augment: bool = False):
    """Build the 24x24 grayscale CNN expecting raw [0, 255] float32 pixel inputs.

    Pixel normalization lives inside the model via layers.Rescaling(1.0 / 255.0)
    so training, validation, and desktop inference share a single scaling step.
    """
    from tensorflow.keras import layers, models

    layer_stack = [layers.Input(shape=input_shape)]
    if augment:
        # Active only during model.fit() training mode; bypassed automatically at inference
        layer_stack.extend(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomBrightness(0.15, value_range=(0, 255)),
                layers.RandomContrast(0.15),
            ]
        )

    layer_stack.extend(
        [
            layers.Rescaling(1.0 / 255.0),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model = models.Sequential(layer_stack)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_tflite_model(model, output_path: Path, quantize_int8: bool = True) -> Path:
    """Convert trained Keras CNN to lightweight TFLite flatbuffer for edge deployment."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize_int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_bytes)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Eye Open/Closed CNN (v3)")
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset root (Closed/ and Open/)")
    parser.add_argument("--output", type=str, default="models/drowsiness_cnn.keras", help="Output model path")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--augment", action="store_true", help="Enable training-only flip & lighting augmentation")
    parser.add_argument("--export_tflite", type=str, default=None, help="Optional .tflite edge output path")
    parser.add_argument("--metrics_out", type=str, default=None, help="Optional JSON evaluation summary path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=["Closed", "Open"],
        color_mode="grayscale",
        image_size=(24, 24),
        batch_size=args.batch_size,
        validation_split=args.val_split,
        subset="training",
        seed=args.seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=["Closed", "Open"],
        color_mode="grayscale",
        image_size=(24, 24),
        batch_size=args.batch_size,
        validation_split=args.val_split,
        subset="validation",
        seed=args.seed,
    )

    model = build_cnn_model(augment=args.augment)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    y_true, y_pred = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    report_str = classification_report(y_true, y_pred, target_names=["Closed", "Open"])
    report_dict = classification_report(y_true, y_pred, target_names=["Closed", "Open"], output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    print("\n=== Validation Classification Report ===")
    print(report_str)
    print("=== Confusion Matrix ===")
    print(cm)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"\n[OK] Saved trained model to {out_path}")

    if args.export_tflite:
        tflite_out = export_tflite_model(model, Path(args.export_tflite))
        print(f"[OK] Exported quantized TFLite edge model to {tflite_out}")

    if args.metrics_out:
        metrics_path = Path(args.metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_params": int(model.count_params()),
            "epochs_ran": len(history.history.get("loss", [])),
            "augment": bool(args.augment),
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
        }
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[OK] Saved evaluation metrics JSON to {metrics_path}")


if __name__ == "__main__":
    main()
