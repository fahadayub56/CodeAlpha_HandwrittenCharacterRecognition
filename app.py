"""Streamlit UI: draw or upload handwritten characters (CNN) or words (CRNN)."""
import inspect
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage
import streamlit as st

from crnn_model import build_inference_model, decode, preprocess_word_image

MODEL_DIR = "models"


def _get_st_canvas():
    try:
        from streamlit.elements import image as _st_image
        from streamlit.elements.lib import image_utils as _st_image_utils

        if not hasattr(_st_image, "image_to_url") and hasattr(_st_image_utils, "image_to_url"):
            _st_image.image_to_url = _st_image_utils.image_to_url
    except Exception:
        pass

    try:
        from streamlit_drawable_canvas import st_canvas

        return st_canvas
    except ImportError:
        return None


@st.cache_resource
def load_character_model(mode: str):
    import tensorflow as tf

    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, f"{mode}_cnn.keras"))
    with open(os.path.join(MODEL_DIR, f"{mode}_labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


@st.cache_resource
def load_word_model():
    import tensorflow as tf

    infer_path = os.path.join(MODEL_DIR, "words_crnn_infer.keras")
    train_path = os.path.join(MODEL_DIR, "words_crnn.keras")
    if os.path.exists(infer_path):
        return tf.keras.models.load_model(infer_path)
    train_model = tf.keras.models.load_model(train_path)
    return build_inference_model(train_model)


def load_metrics(mode: str):
    path = os.path.join(MODEL_DIR, f"{mode}_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _otsu_threshold(arr: np.ndarray) -> float:
    """Compute Otsu threshold for a float32 array in [0, 255]."""
    vals = np.clip(arr, 0.0, 255.0).astype("uint8").ravel()
    hist = np.bincount(vals, minlength=256).astype("float64")
    total = vals.size
    if total == 0:
        return 0.0
    sum_total = np.dot(np.arange(256, dtype="float64"), hist)
    sum_bg = 0.0
    weight_bg = 0.0
    best_var = -1.0
    best_t = 0.0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0.0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = float(t)
    return best_t


def _remove_small_components(arr: np.ndarray) -> np.ndarray:
    """Keep primary glyph components and discard isolated noise specks."""
    mask = arr > 0
    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if num_features <= 1:
        return arr
    counts = np.bincount(labeled.ravel())[1:]
    max_area = counts.max()
    keep = np.zeros(num_features + 1, dtype=bool)
    min_keep = max(4.0, 0.03 * max_area)
    for idx, area in enumerate(counts, start=1):
        if area >= min_keep:
            keep[idx] = True
    return np.where(keep[labeled], arr, 0.0)


def preprocess(img: Image.Image, invert: bool | None = None) -> np.ndarray:
    """MNIST style: white glyph on black, cropped, fit in 20x20, centered by mass in 28x28.

    When invert is None, polarity is auto-detected from the image border.
    """
    img = ImageOps.exif_transpose(img)

    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        if invert is None:
            alpha = np.asarray(rgba)[..., 3]
            opaque = np.asarray(rgba.convert("L"))[alpha > 20]
            dark_ink = opaque.size > 0 and float(opaque.mean()) < 128.0
            bg_color = (255, 255, 255) if dark_ink else (0, 0, 0)
        else:
            bg_color = (255, 255, 255) if invert else (0, 0, 0)
        bg = Image.new("RGBA", rgba.size, bg_color + (255,))
        img = Image.alpha_composite(bg, rgba).convert("RGB")

    g_arr = np.asarray(img.convert("L"), dtype="float32")
    if invert is None:
        border = np.concatenate([g_arr[0, :], g_arr[-1, :], g_arr[:, 0], g_arr[:, -1]])
        should_invert = float(np.median(border)) > 127.0
    else:
        should_invert = invert

    a = (255.0 - g_arr) if should_invert else g_arr.copy()

    # Flatten uneven paper illumination / gray backgrounds on larger photos.
    h0, w0 = a.shape
    if max(h0, w0) >= 32 and float(np.median(a)) > 12.0:
        scale_bg = 128.0 / max(h0, w0)
        bw = max(8, int(round(w0 * scale_bg)))
        bh = max(8, int(round(h0 * scale_bg)))
        small_bg = np.asarray(
            Image.fromarray(np.clip(a, 0.0, 255.0).astype("uint8")).resize((bw, bh), Image.BILINEAR),
            dtype="float32",
        )
        opened = ndimage.grey_opening(small_bg, size=(25, 25))
        bg_est = np.asarray(
            Image.fromarray(np.clip(opened, 0.0, 255.0).astype("uint8")).resize((w0, h0), Image.BILINEAR),
            dtype="float32",
        )
        a = np.clip(a - bg_est, 0.0, 255.0)

    if a.max() <= 15.0:
        return np.zeros((28, 28), dtype="float32")

    thresh = max(15.0, min(60.0, 0.55 * _otsu_threshold(a)))
    a = np.where(a < thresh, 0.0, a)
    a = _remove_small_components(a)
    if a.max() == 0:
        return np.zeros((28, 28), dtype="float32")

    ys, xs = np.nonzero(a)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape

    # Slightly thicken thin pen strokes (or narrow glyphs like '1') before 20x20 downscaling.
    s = 20.0 / max(h, w)
    if max(h, w) > 40 and (float((a > 0).mean()) < 0.20 or min(h, w) * s < 2.2):
        k = max(2, min(7, max(h, w) // 25))
        pad = k // 2 + 1
        a = np.pad(a, pad, mode="constant", constant_values=0.0)
        a = ndimage.grey_dilation(a, size=(k, k))
        ys, xs = np.nonzero(a)
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = a.shape
        s = 20.0 / max(h, w)
    small = Image.fromarray(np.clip(a, 0.0, 255.0).astype("uint8")).resize(
        (max(1, int(round(w * s))), max(1, int(round(h * s)))),
        Image.LANCZOS,
    )
    small_arr = np.asarray(small, dtype="float32")
    nz = small_arr[small_arr > 0]
    if nz.size > 0:
        peak = float(np.percentile(nz, 98))
        if peak > 0.0:
            small_arr = np.clip(small_arr * (255.0 / peak), 0.0, 255.0)

    canvas = np.zeros((28, 28), dtype="float32")
    sh, sw = small_arr.shape
    top, left = (28 - sh) // 2, (28 - sw) // 2
    canvas[top:top + sh, left:left + sw] = small_arr

    if canvas.sum() == 0:
        return canvas
    cy, cx = ndimage.center_of_mass(canvas)
    if not (np.isnan(cy) or np.isnan(cx)):
        canvas = ndimage.shift(canvas, (13.5 - cy, 13.5 - cx), order=1, mode="constant")
    return np.clip(canvas, 0.0, 255.0) / 255.0


def render_character_prediction(model, labels, img: Image.Image | None, invert: bool | None) -> None:
    if img is None:
        st.info("Draw a character on the canvas or upload an image.")
        return

    x = preprocess(img, invert)
    probs = model.predict(x[None, ..., None], verbose=0)[0]
    top3 = probs.argsort()[::-1][:3]

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.markdown("**Model input (28x28)**")
        st.image((x * 255).astype("uint8"), width=140, clamp=True)
    with c2:
        st.metric("Prediction", labels[top3[0]], f"{probs[top3[0]] * 100:.1f}%")
        for i in top3[1:]:
            st.write(f"{labels[i]}: {probs[i] * 100:.1f}%")
    with c3:
        df = pd.DataFrame({"Class": [labels[i] for i in top3], "Probability": probs[top3]})
        st.bar_chart(df.set_index("Class"))


def render_word_prediction(word_model, img: Image.Image | None, invert: bool | None) -> None:
    if img is None:
        st.info("Draw a word on the canvas or upload a word image.")
        return

    x = preprocess_word_image(img, invert=invert)
    preds = word_model.predict(x[None, ...], verbose=0)
    text = decode(preds)[0]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Model input (128x32)**")
        preview = np.transpose(x[..., 0], (1, 0))
        st.image((preview * 255).astype("uint8"), width=256, clamp=True)
    with c2:
        st.metric("Predicted word", text if text else "(blank)")


def main():
    st.set_page_config(page_title="Handwritten Character Recognition", page_icon="✍️", layout="wide")
    st.title("✍️ Handwritten Character Recognition")
    st.caption("CNN for digits (MNIST) / letters (EMNIST), plus optional CRNN word recognition.")

    mode_labels = {
        "digits": "Digits (0-9)",
        "letters": "Letters (A-Z)",
        "words": "Words (CRNN)",
    }
    with st.sidebar:
        mode = st.radio("Model", ["digits", "letters", "words"], format_func=lambda m: mode_labels[m])
        stroke = st.slider("Brush size", 6, 40, 20 if mode != "words" else 10)
        metrics = load_metrics(mode)
        if metrics:
            if "test_accuracy" in metrics:
                st.metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
            elif "val_word_accuracy" in metrics:
                st.metric("Val word accuracy", f"{metrics['val_word_accuracy'] * 100:.2f}%")

    if mode == "words":
        infer_exists = os.path.exists(os.path.join(MODEL_DIR, "words_crnn_infer.keras"))
        train_exists = os.path.exists(os.path.join(MODEL_DIR, "words_crnn.keras"))
        if not (infer_exists or train_exists):
            st.warning("No words CRNN model found. Run `python train_crnn.py` first.")
            st.stop()
        word_model = load_word_model()
        char_model, char_labels = None, None
    else:
        if not os.path.exists(os.path.join(MODEL_DIR, f"{mode}_cnn.keras")):
            st.warning(f"No {mode} model found. Run `python train.py --mode {mode}` first.")
            st.stop()
        char_model, char_labels = load_character_model(mode)
        word_model = None

    tab_draw, tab_upload = st.tabs(["🖌️ Draw", "📤 Upload image"])

    with tab_draw:
        draw_img = None
        st_canvas = _get_st_canvas()
        if st_canvas is None:
            st.warning(
                "Drawing canvas requires `streamlit-drawable-canvas`. "
                "Install it or use the Upload image tab."
            )
        else:
            w, h = (512, 128) if mode == "words" else (280, 280)
            canvas_kwargs = dict(
                fill_color="black",
                stroke_width=stroke,
                stroke_color="white",
                background_color="black",
                width=w,
                height=h,
                drawing_mode="freedraw",
                key=f"canvas_{mode}",
            )
            if "return_image_data" in inspect.signature(st_canvas).parameters:
                canvas_kwargs["return_image_data"] = True
            res = st_canvas(**canvas_kwargs)
            if res.image_data is not None and res.image_data[..., :3].max() > 0:
                draw_img = Image.fromarray(res.image_data.astype("uint8")).convert("RGB")

        if mode == "words":
            render_word_prediction(word_model, draw_img, invert=False)
        else:
            render_character_prediction(char_model, char_labels, draw_img, invert=False)

    with tab_upload:
        upload_img = None
        invert_upload: bool | None = None
        prompt = "Upload a word image" if mode == "words" else "Upload a photo of a single character"
        up = st.file_uploader(prompt, type=["png", "jpg", "jpeg"], key=f"upload_{mode}")
        if up is not None:
            upload_img = ImageOps.exif_transpose(Image.open(up))
            polarity = st.radio(
                "Image background",
                ["Auto-detect", "Light (dark ink)", "Dark (white ink)"],
                horizontal=True,
                key=f"polarity_{mode}",
            )
            invert_upload = {"Auto-detect": None, "Light (dark ink)": True, "Dark (white ink)": False}[polarity]
            st.image(upload_img, width=240 if mode == "words" else 200)

        if mode == "words":
            render_word_prediction(word_model, upload_img, invert=invert_upload)
        else:
            render_character_prediction(char_model, char_labels, upload_img, invert=invert_upload)


if __name__ == "__main__":
    main()
