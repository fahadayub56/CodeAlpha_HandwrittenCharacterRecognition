"""Train a CNN for handwritten digits (MNIST) or letters (EMNIST Letters).

Usage:
    python train.py --mode digits  --epochs 15
    python train.py --mode letters --epochs 20
"""
import argparse
import json
import os
import string

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models


def load_digits():
    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
    return x_tr, y_tr, x_te, y_te, [str(i) for i in range(10)]


def load_letters():
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise RuntimeError(
            "tensorflow-datasets is required for --mode letters. "
            "Install it with: pip install tensorflow-datasets"
        ) from exc

    def to_np(split):
        ds = tfds.load("emnist/letters", split=split, as_supervised=True, batch_size=-1)
        x, y = tfds.as_numpy(ds)
        # EMNIST images are stored transposed; fix orientation.
        x = np.transpose(x.squeeze(-1), (0, 2, 1))
        return x, y - 1  # labels 1..26 -> 0..25

    x_tr, y_tr = to_np("train")
    x_te, y_te = to_np("test")
    return x_tr, y_tr, x_te, y_te, list(string.ascii_uppercase)


def build_model(n_classes):
    aug = tf.keras.Sequential([
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
    ], name="augmentation")

    model = models.Sequential([
        layers.Input((28, 28, 1)),
        aug,
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["digits", "letters"], default="digits")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    if not 0.0 < args.val_split < 0.5:
        raise ValueError("--val-split must be between 0 and 0.5")

    tf.keras.utils.set_random_seed(args.seed)

    x_tr, y_tr, x_te, y_te, labels = load_digits() if args.mode == "digits" else load_letters()
    x_tr = (x_tr.astype("float32") / 255.0)[..., None]
    x_te = (x_te.astype("float32") / 255.0)[..., None]

    # Hold out a stratified validation split so the test set is never leaked into callbacks.
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_tr, y_tr, test_size=args.val_split, stratify=y_tr, random_state=args.seed
    )
    print(f"Train {x_tr.shape}, Val {x_val.shape}, Test {x_te.shape}, classes {len(labels)}")

    model = build_model(len(labels))
    model.summary()
    cbs = [
        callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, min_lr=1e-5),
    ]
    history = model.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=cbs,
    )

    loss, acc = model.evaluate(x_te, y_te, verbose=0)
    print(f"Test loss: {loss:.4f}, Test accuracy: {acc:.4f}")
    pred = model.predict(x_te, verbose=0).argmax(1)
    print(classification_report(y_te, pred, target_names=labels))

    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.out, f"{args.mode}_cnn.keras")
    labels_path = os.path.join(args.out, f"{args.mode}_labels.json")
    metrics_path = os.path.join(args.out, f"{args.mode}_metrics.json")

    model.save(model_path)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    metrics = {
        "mode": args.mode,
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "epochs_trained": len(history.history.get("loss", [])),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "classification_report": classification_report(
            y_te, pred, target_names=labels, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved to {model_path} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
