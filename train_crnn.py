"""Train the optional CRNN + CTC word recognition model.

Usage:
    # Train on synthetic word images (works out of the box):
    python train_crnn.py --epochs 10 --num-samples 4000

    # Train on a custom folder with labels.csv (filename,label) or IAM words.txt:
    python train_crnn.py --data-dir path/to/words_dataset --epochs 20
"""
import argparse
import csv
import json
import os
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import callbacks

from crnn_model import (
    CHARS,
    IMG_H,
    IMG_W,
    build_crnn,
    build_inference_model,
    decode,
    encode_batch,
    encode_label,
    preprocess_word_image,
)

# Max characters safely decodable with IMG_W // 4 = 32 CTC timesteps (allows repeated chars).
MAX_WORD_LEN = 12


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "arial.ttf",
        "calibri.ttf",
        "segoepr.ttf",
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_synthetic_dataset(num_samples: int, seed: int = 42):
    """Generate synthetic word images (white ink on black) for CRNN training/testing."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    alphabet = string.ascii_letters + string.digits
    fonts = [_load_font(sz) for sz in (18, 20, 22)]

    images = []
    texts = []
    for _ in range(num_samples):
        length = rng.randint(2, 8)
        word = "".join(rng.choice(alphabet) for _ in range(length))
        canvas = Image.new("L", (IMG_W, IMG_H), 0)
        draw = ImageDraw.Draw(canvas)
        font = rng.choice(fonts)
        x = rng.randint(2, 10)
        y = rng.randint(2, 8)
        draw.text((x, y), word, fill=rng.randint(200, 255), font=font)
        if rng.random() < 0.4:
            canvas = canvas.rotate(rng.uniform(-4.0, 4.0), fillcolor=0)
        if rng.random() < 0.3:
            canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.5))

        arr = np.asarray(canvas, dtype="float32")
        noise = np_rng.normal(0.0, 6.0, size=arr.shape).astype("float32")
        arr = np.clip(arr + noise, 0.0, 255.0).astype("uint8")
        images.append(preprocess_word_image(arr, invert=False))
        texts.append(word)

    return np.stack(images, axis=0), texts


def _parse_labels_csv(csv_path: str, data_dir: str) -> list[tuple[str, str]]:
    pairs = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            fname, label = row[0].strip(), row[1].strip()
            if fname.lower() in ("filename", "image", "file", "path") and label.lower() in ("label", "text", "word"):
                continue
            img_path = fname if os.path.isabs(fname) else os.path.join(data_dir, fname)
            if os.path.exists(img_path) and label:
                pairs.append((img_path, label))
    return pairs


def _parse_iam_words_txt(txt_path: str, data_dir: str) -> list[tuple[str, str]]:
    pairs = []
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 9 or parts[1] != "ok":
                continue
            word_id = parts[0]
            label = " ".join(parts[8:])
            segs = word_id.split("-")
            rel = os.path.join(segs[0], f"{segs[0]}-{segs[1]}", f"{word_id}.png") if len(segs) >= 2 else f"{word_id}.png"
            candidates = [
                os.path.join(data_dir, rel),
                os.path.join(data_dir, "words", rel),
                os.path.join(data_dir, f"{word_id}.png"),
            ]
            img_path = next((p for p in candidates if os.path.exists(p)), None)
            if img_path and label:
                pairs.append((img_path, label))
    return pairs


def load_dataset_from_dir(data_dir: str, invert: bool = True):
    """Load word images and labels from labels.csv or IAM words.txt."""
    csv_path = os.path.join(data_dir, "labels.csv")
    txt_path = os.path.join(data_dir, "words.txt")
    if os.path.exists(csv_path):
        pairs = _parse_labels_csv(csv_path, data_dir)
    elif os.path.exists(txt_path):
        pairs = _parse_iam_words_txt(txt_path, data_dir)
    else:
        raise FileNotFoundError(
            f"Expected labels.csv or words.txt inside {data_dir}"
        )

    images, texts = [], []
    for img_path, label in pairs:
        filtered = "".join(ch for ch in label if ch in CHARS)[:MAX_WORD_LEN]
        if not filtered or not encode_label(filtered):
            continue
        with Image.open(img_path) as im:
            images.append(preprocess_word_image(im, invert=invert))
        texts.append(filtered)

    if not images:
        raise RuntimeError(f"No valid labeled images found in {data_dir}")
    return np.stack(images, axis=0), texts


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="Directory with labels.csv or IAM words.txt")
    ap.add_argument("--no-invert", action="store_true", help="Disable inversion for white-on-black images")
    ap.add_argument("--num-samples", type=int, default=4000, help="Synthetic samples if --data-dir is omitted")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    if not 0.0 < args.val_split < 0.5:
        raise ValueError("--val-split must be between 0 and 0.5")

    tf.keras.utils.set_random_seed(args.seed)

    if args.data_dir:
        x_all, texts = load_dataset_from_dir(args.data_dir, invert=not args.no_invert)
    else:
        print(f"Generating {args.num_samples} synthetic word samples...")
        x_all, texts = generate_synthetic_dataset(args.num_samples, seed=args.seed)

    y_all = encode_batch(texts)
    x_tr, x_val, y_tr, y_val, _, texts_val = train_test_split(
        x_all, y_all, texts, test_size=args.val_split, random_state=args.seed
    )
    print(f"Train {x_tr.shape}, Val {x_val.shape}, chars {len(CHARS)}")

    model = build_crnn()
    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, min_lr=1e-5),
    ]
    history = model.fit(
        [x_tr, y_tr],
        validation_data=([x_val, y_val],),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=cbs,
    )

    infer_model = build_inference_model(model)
    preds = decode(infer_model.predict(x_val, verbose=0))
    exact_matches = sum(p == t for p, t in zip(preds, texts_val))
    word_acc = exact_matches / max(1, len(texts_val))
    total_chars = sum(len(t) for t in texts_val)
    edit_dist = sum(_levenshtein(p, t) for p, t in zip(preds, texts_val))
    cer = edit_dist / max(1, total_chars)
    print(f"Val word accuracy: {word_acc:.4f}, CER: {cer:.4f}")

    os.makedirs(args.out, exist_ok=True)
    train_path = os.path.join(args.out, "words_crnn.keras")
    infer_path = os.path.join(args.out, "words_crnn_infer.keras")
    chars_path = os.path.join(args.out, "words_chars.json")
    metrics_path = os.path.join(args.out, "words_metrics.json")

    model.save(train_path)
    infer_model.save(infer_path)
    with open(chars_path, "w", encoding="utf-8") as f:
        json.dump(list(CHARS), f, indent=2)

    metrics = {
        "mode": "words",
        "val_word_accuracy": float(word_acc),
        "val_cer": float(cer),
        "epochs_trained": len(history.history.get("loss", [])),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved CRNN models to {train_path} and {infer_path}")


if __name__ == "__main__":
    main()
