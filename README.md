# 🖐️ Hand Gesture Recognition

**Deep Learning Image Classification** — Classify hand gestures in real-time using CNN, SVM, PCA & GAN with MediaPipe landmarks.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-green)

## Architecture

```
  Webcam / Image
       │
       ▼
  MediaPipe Hand Landmarker ──► 21 landmarks (x,y,z) = 63 features
       │
       ├──► CNN (1D-CNN)  ──► Gesture Prediction
       ├──► SVM (baseline) ──► Gesture Prediction
       ├──► PCA / t-SNE   ──► Feature Visualization
       └──► GAN (cGAN)    ──► Synthetic Data Augmentation
```

## Gesture Classes

| # | Gesture | Emoji |
|---|---------|-------|
| 0 | thumbs_up | 👍 |
| 1 | thumbs_down | 👎 |
| 2 | peace | ✌️ |
| 3 | open_palm | ✋ |
| 4 | fist | ✊ |
| 5 | point_up | 👆 |
| 6 | rock | 🤟 |
| 7 | ok | 👌 |
| 8 | call_me | 🤙 |
| 9 | one | ☝️ |

## Quick Start

### 1. Setup
```bash
cd dlt-hand-gesture
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Collect Data
```bash
python -m src.data.collect
```
- Press **0-9** to select gesture class
- Press **SPACE** to record a sample (while showing your hand)
- Press **Q** to quit
- Aim for ~200-300 samples per class

### 3. Train Models

```bash
# Train GAN first (generates synthetic augmentation data)
python -m src.train_gan

# Train CNN
python -m src.train_cnn

# Train SVM (raw landmarks + CNN features)
python -m src.train_svm
```

### 4. Evaluate & Visualize
```bash
# Generate PCA/t-SNE plots
python -m src.visualization.pca

# Compare all models
python -m src.evaluate
```

### 5. Launch Demo 🚀
```bash
python app/demo.py
```
Open `http://localhost:7860` — show your hand to the webcam!

## Project Structure

```
dlt-hand-gesture/
├── app/
│   └── demo.py              # Gradio live webcam demo
├── configs/
│   └── config.yaml          # Hyperparameters & settings
├── data/raw/                # Collected landmark CSVs
├── src/
│   ├── data/
│   │   ├── collect.py       # Webcam data collection
│   │   ├── dataset.py       # PyTorch Dataset & DataLoader
│   │   └── preprocess.py    # Normalization & feature engineering
│   ├── models/
│   │   ├── cnn.py           # 1D-CNN classifier
│   │   ├── gan.py           # Conditional GAN
│   │   └── svm.py           # SVM classifier
│   ├── visualization/
│   │   └── pca.py           # PCA & t-SNE visualization
│   ├── train_cnn.py         # CNN training pipeline
│   ├── train_gan.py         # GAN training pipeline
│   ├── train_svm.py         # SVM training pipeline
│   └── evaluate.py          # Model comparison
├── outputs/
│   ├── models/              # Saved model checkpoints
│   ├── plots/               # Generated visualizations
│   └── metrics/             # Evaluation results (JSON)
├── requirements.txt
└── README.md
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Hand Detection | MediaPipe Hands |
| Deep Learning | PyTorch (1D-CNN) |
| Classical ML | scikit-learn (SVM) |
| Augmentation | Conditional GAN |
| Visualization | PCA, t-SNE, matplotlib |
| Demo | Gradio |
