import os
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import tensorflow as tf

from app import preprocess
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
from train import build_model
from train_crnn import generate_synthetic_dataset, load_dataset_from_dir


class TestCharacterCNN(unittest.TestCase):
    def test_build_train_save_load(self):
        model = build_model(10)
        x = np.random.rand(8, 28, 28, 1).astype("float32")
        y = np.arange(8) % 10
        model.fit(x, y, epochs=1, batch_size=4, verbose=0)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test_cnn.keras")
            model.save(path)
            reloaded = tf.keras.models.load_model(path)
            preds = reloaded.predict(x, verbose=0)
            self.assertEqual(preds.shape, (8, 10))
            np.testing.assert_allclose(preds.sum(axis=-1), np.ones(8), atol=1e-4)


class TestAppPreprocess(unittest.TestCase):
    def test_blank_image(self):
        img = Image.new("RGB", (100, 100), (0, 0, 0))
        out = preprocess(img, invert=False)
        self.assertEqual(out.shape, (28, 28))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(float(out.max()), 0.0)

    def test_off_center_centering_and_bounds(self):
        img = Image.new("RGB", (200, 200), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, 50, 90], fill=(255, 255, 255))
        out = preprocess(img, invert=False)
        self.assertEqual(out.shape, (28, 28))
        self.assertFalse(np.isnan(out).any())
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        cy, cx = ndimage.center_of_mass(out)
        self.assertAlmostEqual(cy, 13.5, delta=1.0)
        self.assertAlmostEqual(cx, 13.5, delta=1.0)

    def test_transparent_rgba_invert(self):
        img = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.line([(30, 20), (30, 100)], fill=(10, 10, 10, 255), width=12)
        out = preprocess(img, invert=True)
        self.assertGreater(float(out.max()), 0.5)
        self.assertLess(float(out.mean()), 0.4)

    def test_uneven_shadowed_paper_and_speck_removal(self):
        grad = np.linspace(155, 220, 320, dtype="float32")[None, :] * np.ones((240, 1), dtype="float32")
        img = Image.fromarray(grad.astype("uint8")).convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.line([(160, 40), (160, 200)], fill=(35, 35, 35), width=10)
        draw.rectangle([4, 4, 7, 7], fill=(20, 20, 20))  # isolated corner speck
        out = preprocess(img, invert=None)
        self.assertEqual(out.shape, (28, 28))
        self.assertGreater(float(out.max()), 0.8)
        self.assertLess(float(out.mean()), 0.25)
        cy, cx = ndimage.center_of_mass(out)
        self.assertAlmostEqual(cy, 13.5, delta=1.5)
        self.assertAlmostEqual(cx, 13.5, delta=1.5)

    def test_auto_polarity_light_and_dark(self):
        light = Image.new("RGB", (120, 120), (240, 240, 240))
        ImageDraw.Draw(light).line([(60, 20), (60, 100)], fill=(20, 20, 20), width=12)
        dark = Image.new("RGB", (120, 120), (15, 15, 15))
        ImageDraw.Draw(dark).line([(60, 20), (60, 100)], fill=(245, 245, 245), width=12)
        out_l = preprocess(light, invert=None)
        out_d = preprocess(dark, invert=None)
        self.assertGreater(float(out_l.max()), 0.8)
        self.assertGreater(float(out_d.max()), 0.8)
        self.assertLess(float(out_l[0, 0]), 0.05)
        self.assertLess(float(out_d[0, 0]), 0.05)


class TestCRNN(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        texts = ["Hello", "World42"]
        encoded = encode_batch(texts)
        self.assertEqual(encoded.shape, (2, 7))
        self.assertEqual(encoded[0, 5], -1.0)
        self.assertEqual(encoded[0, 6], -1.0)

        # Build one-hot CTC probabilities spaced by blank tokens.
        n_classes = len(CHARS) + 1
        blank = len(CHARS)
        probs = np.zeros((2, 20, n_classes), dtype="float32")
        probs[:, :, blank] = 1.0
        for b, text in enumerate(texts):
            for idx, ch_id in enumerate(encode_label(text)):
                t = idx * 2
                probs[b, t, :] = 0.0
                probs[b, t, ch_id] = 1.0

        self.assertEqual(decode(probs), texts)

    def test_preprocess_word_image(self):
        img = Image.new("RGBA", (160, 40), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), "Test", fill=(0, 0, 0, 255))
        arr = preprocess_word_image(img, invert=True)
        self.assertEqual(arr.shape, (IMG_W, IMG_H, 1))
        self.assertEqual(arr.dtype, np.float32)
        self.assertGreaterEqual(float(arr.min()), 0.0)
        self.assertLessEqual(float(arr.max()), 1.0)

    def test_crnn_fit_save_load_and_inference(self):
        x, texts = generate_synthetic_dataset(8, seed=7)
        y = encode_batch(texts)
        model = build_crnn()
        model.fit([x, y], validation_data=([x, y],), epochs=1, batch_size=4, verbose=0)

        with tempfile.TemporaryDirectory() as tmp:
            train_path = os.path.join(tmp, "words_crnn.keras")
            infer_path = os.path.join(tmp, "words_crnn_infer.keras")
            model.save(train_path)
            reloaded_train = tf.keras.models.load_model(train_path)
            infer = build_inference_model(reloaded_train)
            infer.save(infer_path)
            reloaded_infer = tf.keras.models.load_model(infer_path)

            preds = reloaded_infer.predict(x[:2], verbose=0)
            self.assertEqual(preds.shape, (2, IMG_W // 4, len(CHARS) + 1))
            decoded = decode(preds)
            self.assertEqual(len(decoded), 2)

    def test_load_dataset_from_dir_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "w1.png")
            img = Image.new("L", (100, 32), 255)
            ImageDraw.Draw(img).text((10, 8), "Cat", fill=0)
            img.save(img_path)

            with open(os.path.join(tmp, "labels.csv"), "w", encoding="utf-8") as f:
                f.write("filename,label\nw1.png,Cat\n")

            x, texts = load_dataset_from_dir(tmp, invert=True)
            self.assertEqual(x.shape, (1, IMG_W, IMG_H, 1))
            self.assertEqual(texts, ["Cat"])


if __name__ == "__main__":
    unittest.main()
