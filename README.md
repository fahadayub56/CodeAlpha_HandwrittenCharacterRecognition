# CodeAlpha: Handwritten Character Recognition

CNN that recognizes handwritten digits (MNIST) or letters A to Z (EMNIST Letters), plus a CRNN + CTC model for handwritten words, with a Streamlit app where you can draw on a canvas or upload a photo.

## Approach
- **Model (Characters):** 3 conv blocks with BatchNorm, Dropout and GlobalAveragePooling, softmax head
- **Augmentation:** random rotation, zoom and translation built into the model
- **Preprocessing (app):** grayscale, transparent-PNG compositing, optional invert, crop to the glyph, fit in 20x20, center by mass in 28x28 (matches MNIST format)
- **Evaluation:** stratified train/validation split (no test-set leakage), held-out test accuracy, confusion matrix, and per-class classification report

## Datasets
Downloaded automatically on first run:
- **MNIST** via `tf.keras.datasets.mnist`
- **EMNIST Letters** via `tensorflow_datasets` (`emnist/letters`)

## Setup
```bash
pip install -r requirements.txt
```

## Train
```bash
python train.py --mode digits  --epochs 15
python train.py --mode letters --epochs 20
```
Saves `models/<mode>_cnn.keras`, `models/<mode>_labels.json`, and `models/<mode>_metrics.json`. Expect about 99% on MNIST and about 93 to 95% on EMNIST Letters.

## Word recognition (CRNN)
`crnn_model.py` implements the CRNN (CNN + BiLSTM + CTC loss) architecture, `CTCLayer` serialization, `encode_label` / `encode_batch`, `preprocess_word_image`, `build_inference_model`, and `decode`. `train_crnn.py` trains it either on synthetic word images or on a custom dataset (`labels.csv` or IAM `words.txt`):
```bash
python train_crnn.py --epochs 15 --num-samples 4000
python train_crnn.py --data-dir path/to/words_dataset --epochs 20
```
Saves `models/words_crnn.keras`, `models/words_crnn_infer.keras`, `models/words_chars.json`, and `models/words_metrics.json`.

## Run the app
```bash
streamlit run app.py
```
Pick **Digits (0-9)**, **Letters (A-Z)**, or **Words (CRNN)** in the sidebar, draw or upload an image, and inspect the preprocessed input alongside the predictions.

## Run tests
```bash
python -m unittest discover -s tests -v
```
