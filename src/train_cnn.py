"""Train the 24x24 Grayscale CNN model for Open vs. Closed eye classification.

Expected dataset directory layout (e.g., Kaggle / MRL Eye Dataset):
    data/eyes/
        Closed/
            img_001.png
            ...
        Open/
            img_001.png
            ...

Reports realistic validation metrics (Accuracy, Precision, Recall, F1-score,
and Confusion Matrix) instead of claiming 100% accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_cnn_model(input_shape=(24, 24, 1), num_classes: int = 2):
    """Build the 24x24 grayscale CNN expecting raw [0, 255] float32 pixel inputs.

    Pixel normalization lives inside the model via layers.Rescaling(1.0 / 255.0)
    so training, validation, and desktop inference share a single scaling step.
    """
    from tensorflow.keras import layers, models

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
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
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Eye Open/Closed CNN")
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset root (Closed/ and Open/)")
    parser.add_argument("--output", type=str, default="models/drowsiness_cnn.keras", help="Output model path")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs (default: 15)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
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

    model = build_cnn_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        )
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    y_true, y_pred = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    print("\n=== Validation Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=["Closed", "Open"]))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_true, y_pred))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"\n[OK] Saved trained model to {out_path}")


if __name__ == "__main__":
    main()
