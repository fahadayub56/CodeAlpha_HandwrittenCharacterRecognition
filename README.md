# CodeAlpha: Handwritten Character & Word Recognition

Handwritten character & word recognition web app built with TensorFlow, Keras, and Streamlit. Uses a CNN for MNIST digits (99.33% test accuracy) and EMNIST letters (A-Z), plus a CRNN (CNN + BiLSTM + CTC loss) for word recognition, featuring interactive canvas drawing, auto-polarity photo upload preprocessing, and top-3 confidence charts.

## Features

- **Character Recognition (`train.py`)**
  - Recognizes handwritten **Digits (`0–9`)** trained on MNIST and **Letters (`A–Z`)** trained on EMNIST Letters.
  - **CNN Architecture:** Built-in augmentation (`RandomRotation`, `RandomZoom`, `RandomTranslation`), 3 convolutional blocks (`32`, `64`, `128` filters) with `BatchNormalization`, `MaxPooling2D`, and `Dropout`, followed by `GlobalAveragePooling2D`, a `256`-unit dense layer, and a softmax head.
  - **Rigorous Evaluation:** Stratified train/validation split (preventing test-set leakage), `EarlyStopping` and `ReduceLROnPlateau` callbacks, held-out test evaluation, confusion matrix, and per-class classification report saved to JSON.
- **Word Recognition (`crnn_model.py`, `train_crnn.py`)**
  - **CRNN + CTC Architecture:** `Conv2D` feature extractor (`32 → 64 → 128` filters) reshaped into a width-wise sequence, `Dense(64)`, two `Bidirectional(LSTM)` layers (`128` and `64` units), and a custom serializable `CTCLayer` (`package="crnn"`).
  - Supports 67 characters (`a-z`, `A-Z`, `0-9`, and `" '-.,"` plus CTC blank) and both greedy and beam-search CTC decoding.
  - Trains out of the box on synthetic word images or on custom datasets (`labels.csv` or IAM `words.txt`), reporting exact word accuracy and Character Error Rate (CER).
- **Interactive Streamlit App (`app.py`)**
  - Switch between **Digits (0-9)**, **Letters (A-Z)**, and **Words (CRNN)** in the sidebar.
  - **Draw** directly on an interactive canvas (`streamlit-drawable-canvas`) with adjustable brush size, or **Upload** `.png`/`.jpg`/`.jpeg` photos with Auto-detect, Light, or Dark background polarity.
  - **MNIST-Style Photo Preprocessing:** EXIF orientation correction, RGBA transparency compositing, automatic border-based polarity detection, morphological grey-opening illumination flattening, Otsu thresholding, small speck removal, thin-stroke dilation, bounding-box cropping, `20×20` aspect-preserving scaling, and center-of-mass alignment in `28×28`.
  - Displays the preprocessed model input (`28×28` or `128×32`) alongside top-3 predictions, confidence scores, probability bar charts, and saved test/validation metrics.

## Benchmark Results

- **MNIST Digits (`models/digits_cnn.keras`):** **99.33% test accuracy** (`0.0195` test loss) over 15 epochs on the 10,000-image held-out test set (see `models/digits_metrics.json`).
- **EMNIST Letters & CRNN Words:** Run the training commands below to generate `letters_cnn.keras` and `words_crnn*.keras` models locally.

## Project Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
├── app.py                   # Streamlit UI & MNIST/word preprocessing pipeline
├── train.py                 # CNN trainer & evaluator for MNIST digits and EMNIST letters
├── crnn_model.py            # CRNN + CTC model, CTCLayer, word preprocessing, and CTC decode
├── train_crnn.py            # Synthetic & custom dataset CRNN trainer with CER evaluation
├── requirements.txt         # Project dependencies
├── models/
│   ├── digits_cnn.keras     # Pre-trained MNIST digits CNN
│   ├── digits_labels.json   # Digit class labels ("0"–"9")
│   └── digits_metrics.json  # Training history, classification report, and confusion matrix
└── tests/
    └── test_project.py      # Unit tests for CNN, preprocessing, and CRNN pipeline
```

## Datasets

Character datasets are downloaded automatically on first training run:
- **MNIST** via `tf.keras.datasets.mnist`
- **EMNIST Letters** via `tensorflow_datasets` (`emnist/letters`, transposed for upright orientation)

## Setup

```bash
pip install -r requirements.txt
```

## Train Character Models (CNN)

```bash
python train.py --mode digits  --epochs 15
python train.py --mode letters --epochs 20
```

Saves `models/<mode>_cnn.keras`, `models/<mode>_labels.json`, and `models/<mode>_metrics.json`.

## Train Word Recognition Model (CRNN + CTC)

Train on generated synthetic word images or provide a folder containing `labels.csv` (`filename,label`) or IAM `words.txt`:

```bash
python train_crnn.py --epochs 15 --num-samples 4000
python train_crnn.py --data-dir path/to/words_dataset --epochs 20
```

Saves `models/words_crnn.keras`, `models/words_crnn_infer.keras`, `models/words_chars.json`, and `models/words_metrics.json`.

## Run the Streamlit App

```bash
streamlit run app.py
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Tech Stack

- **Deep Learning:** TensorFlow (`>=2.15`), Keras
- **Data & Image Processing:** TensorFlow Datasets, NumPy, Pandas, SciPy, scikit-learn, Pillow
- **Web Interface:** Streamlit (`>=1.39`), `streamlit-drawable-canvas`
