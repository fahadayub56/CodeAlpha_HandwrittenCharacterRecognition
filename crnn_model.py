"""Optional extension: CRNN + CTC for full word recognition (e.g. IAM Words dataset).

CNN extracts visual features, a BiLSTM models the character sequence left to right,
and CTC loss aligns predictions with the label text without per-character boxes.
"""
import string

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras import layers, models

CHARS = string.ascii_letters + string.digits + " '-.,"
CHAR_TO_IDX = {ch: idx for idx, ch in enumerate(CHARS)}
IMG_W, IMG_H = 128, 32


@tf.keras.utils.register_keras_serializable(package="crnn")
class CTCLayer(layers.Layer):
    """Computes CTC loss during training and passes predictions through unchanged."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, y_true, y_pred):
        y_true_int = tf.cast(y_true, "int64")
        batch = tf.cast(tf.shape(y_true)[0], "int64")
        in_len = tf.fill((batch, 1), tf.cast(tf.shape(y_pred)[1], "int64"))
        lab_len = tf.math.count_nonzero(y_true_int + 1, axis=1, keepdims=True)  # pad = -1
        loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, in_len, lab_len)
        self.add_loss(tf.reduce_mean(loss))
        return y_pred

    def get_config(self):
        return super().get_config()


def build_crnn(n_chars: int = len(CHARS)) -> models.Model:
    """Build the training CRNN model taking [image (W, H, 1), label] inputs."""
    img = layers.Input((IMG_W, IMG_H, 1), name="image")
    labels = layers.Input((None,), dtype="float32", name="label")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(img)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    # (W/4, H/4, 128) -> sequence over width
    x = layers.Reshape((IMG_W // 4, (IMG_H // 4) * 128))(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    out = layers.Dense(n_chars + 1, activation="softmax", name="chars")(x)  # +1 for CTC blank
    out = CTCLayer(name="ctc")(labels, out)

    model = models.Model([img, labels], out)
    model.compile(optimizer="adam")
    return model


def build_inference_model(train_model: models.Model) -> models.Model:
    """Extract the image-only prediction model from a trained CRNN model."""
    image_input = train_model.inputs[0] if train_model.inputs else train_model.get_layer("image").output
    return models.Model(
        inputs=image_input,
        outputs=train_model.get_layer("chars").output,
    )


def encode_label(text: str, strict: bool = False) -> list[int]:
    """Encode a word string into character indices from CHARS."""
    encoded = []
    for ch in text:
        if ch in CHAR_TO_IDX:
            encoded.append(CHAR_TO_IDX[ch])
        elif strict:
            raise ValueError(f"Unsupported character {ch!r} for CRNN vocabulary")
    return encoded


def encode_batch(texts: list[str], max_len: int | None = None, pad_value: int = -1) -> np.ndarray:
    """Encode and right-pad a batch of strings with pad_value (-1 by default)."""
    seqs = [encode_label(t) for t in texts]
    if max_len is None:
        max_len = max((len(s) for s in seqs), default=1)
    max_len = max(1, max_len)
    arr = np.full((len(seqs), max_len), pad_value, dtype="float32")
    for i, seq in enumerate(seqs):
        trunc = seq[:max_len]
        if trunc:
            arr[i, :len(trunc)] = trunc
    return arr


def preprocess_word_image(
    img: Image.Image | np.ndarray,
    invert: bool | None = False,
    img_w: int = IMG_W,
    img_h: int = IMG_H,
) -> np.ndarray:
    """Resize/pad a word image into (img_w, img_h, 1) float32 [0, 1] (white ink on black)."""
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img.astype("uint8"))
    else:
        pil = ImageOps.exif_transpose(img)

    if pil.mode in ("RGBA", "LA") or ("transparency" in pil.info):
        rgba = pil.convert("RGBA")
        if invert is None:
            alpha = np.asarray(rgba)[..., 3]
            opaque = np.asarray(rgba.convert("L"))[alpha > 20]
            dark_ink = opaque.size > 0 and float(opaque.mean()) < 128.0
            bg_color = (255, 255, 255) if dark_ink else (0, 0, 0)
        else:
            bg_color = (255, 255, 255) if invert else (0, 0, 0)
        bg = Image.new("RGBA", rgba.size, bg_color + (255,))
        pil = Image.alpha_composite(bg, rgba).convert("RGB")

    gray_arr = np.asarray(pil.convert("L"), dtype="float32")
    if invert is None:
        border = np.concatenate([gray_arr[0, :], gray_arr[-1, :], gray_arr[:, 0], gray_arr[:, -1]])
        should_invert = float(np.median(border)) > 127.0
    else:
        should_invert = invert

    if should_invert:
        gray_arr = 255.0 - gray_arr
    gray = Image.fromarray(np.clip(gray_arr, 0.0, 255.0).astype("uint8"))

    w, h = gray.size
    if w == 0 or h == 0:
        return np.zeros((img_w, img_h, 1), dtype="float32")

    scale = min(img_w / w, img_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = gray.resize((new_w, new_h), Image.LANCZOS)

    # Pad to (img_h, img_w): left-aligned horizontally, centered vertically.
    canvas = np.zeros((img_h, img_w), dtype="float32")
    top = (img_h - new_h) // 2
    canvas[top:top + new_h, :new_w] = np.asarray(resized, dtype="float32")

    # Transpose (H, W) -> (W, H) to match (IMG_W, IMG_H, 1) time-major input.
    transposed = np.transpose(canvas, (1, 0)) / 255.0
    return np.clip(transposed, 0.0, 1.0)[..., None]


def decode(pred, greedy: bool = True, beam_width: int = 10) -> list[str]:
    """CTC decode a batch of predictions (B, T, C) into strings."""
    pred_tensor = tf.convert_to_tensor(pred, dtype=tf.float32)
    if pred_tensor.ndim == 2:
        pred_tensor = pred_tensor[None, ...]
    batch_size = tf.shape(pred_tensor)[0]
    time_steps = tf.shape(pred_tensor)[1]
    lens = tf.fill((batch_size,), time_steps)
    seqs = tf.keras.backend.ctc_decode(
        pred_tensor, input_length=lens, greedy=greedy, beam_width=beam_width
    )[0][0]
    return ["".join(CHARS[i] for i in s if 0 <= i < len(CHARS)) for s in seqs.numpy()]


if __name__ == "__main__":
    build_crnn().summary()
