"""
Live Demo Application - Hand Gesture Recognition with Gradio.

Real-time webcam-based hand gesture recognition with:
- MediaPipe Tasks API hand landmark detection & skeleton overlay
- CNN and SVM prediction side-by-side
- Confidence visualization
- PCA & GAN tabs for exploration

Usage:
    python app/demo.py
"""

import os
import sys
import urllib.request

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import torch
import yaml

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import normalize_landmarks
from src.models.cnn import HandGestureCNN
from src.models.svm import HandGestureSVM


# ---- Constants ----
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = "models/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def download_model():
    """Download the hand landmarker model if not present."""
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print(f"Downloading hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


def draw_landmarks_on_frame(frame, hand_landmarks):
    """Draw hand landmarks and connections on the frame."""
    h, w = frame.shape[:2]

    points = []
    for lm in hand_landmarks:
        px = int(lm.x * w)
        py = int(lm.y * h)
        points.append((px, py))

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)

    for i, (px, py) in enumerate(points):
        color = (0, 0, 255) if i in [4, 8, 12, 16, 20] else (255, 0, 0)
        cv2.circle(frame, (px, py), 5, color, -1)
        cv2.circle(frame, (px, py), 5, (255, 255, 255), 1)

    return frame


class GestureRecognizer:
    """Real-time gesture recognizer using MediaPipe Tasks API + trained models."""

    def __init__(self, config_path="configs/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Download and initialize MediaPipe Tasks API
        download_model()

        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,  # Process individual frames
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        # Load trained models
        self.cnn = None
        self.svm = None
        self.class_names = self.config["data"]["gesture_classes"]

        self._load_models()

    def _load_models(self):
        """Load trained CNN and SVM models."""
        models_dir = self.config["output"]["models_dir"]

        # Load CNN
        cnn_path = os.path.join(models_dir, "cnn_best.pth")
        if os.path.exists(cnn_path):
            checkpoint = torch.load(cnn_path, map_location=self.device, weights_only=True)
            self.cnn = HandGestureCNN(num_classes=checkpoint["num_classes"]).to(self.device)
            self.cnn.load_state_dict(checkpoint["model_state_dict"])
            self.cnn.eval()
            self.class_names = checkpoint["class_names"]
            print(f"✓ CNN loaded from {cnn_path}")
        else:
            print(f"✗ CNN model not found at {cnn_path}")

        # Load SVM
        svm_path = os.path.join(models_dir, "svm_raw.pkl")
        if os.path.exists(svm_path):
            self.svm = HandGestureSVM()
            self.svm.load(svm_path)
            print(f"✓ SVM loaded from {svm_path}")
        else:
            print(f"✗ SVM model not found at {svm_path}")

    def _extract_landmarks(self, hand_landmarks):
        """Extract flat landmark array from Tasks API result."""
        landmarks = []
        for lm in hand_landmarks:
            landmarks.extend([lm.x, lm.y, lm.z])
        return np.array(landmarks, dtype=np.float32)

    def _predict_cnn(self, features):
        """Predict with CNN."""
        if self.cnn is None:
            return None, None
        with torch.no_grad():
            x = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            logits = self.cnn(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = np.argmax(probs)
        return self.class_names[pred], probs

    def _predict_svm(self, features):
        """Predict with SVM."""
        if self.svm is None:
            return None, None
        probs = self.svm.predict_proba(features.reshape(1, -1))[0]
        pred = np.argmax(probs)
        return self.class_names[pred], probs

    def process_frame(self, frame):
        """Process a single frame: detect hand, predict gesture, annotate."""
        if frame is None:
            return frame, "No frame", None

        # Convert to MediaPipe Image (expects RGB, Gradio gives RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

        # Detect using Tasks API (IMAGE mode)
        results = self.landmarker.detect(mp_image)

        cnn_text = "CNN: No hand detected"
        svm_text = "SVM: No hand detected"
        confidence_plot = None

        # Work on a BGR copy for OpenCV drawing
        display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        if results.hand_landmarks:
            hand_lms = results.hand_landmarks[0]

            # Draw skeleton
            draw_landmarks_on_frame(display, hand_lms)

            # Extract and normalize landmarks
            raw_landmarks = self._extract_landmarks(hand_lms)
            norm_landmarks = normalize_landmarks(raw_landmarks.reshape(1, -1))[0]

            # CNN prediction
            cnn_pred, cnn_probs = self._predict_cnn(norm_landmarks)
            if cnn_pred:
                cnn_conf = np.max(cnn_probs) * 100
                cnn_text = f"CNN: {cnn_pred} ({cnn_conf:.1f}%)"
                cv2.putText(display, cnn_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # SVM prediction
            svm_pred, svm_probs = self._predict_svm(norm_landmarks)
            if svm_pred:
                svm_conf = np.max(svm_probs) * 100
                svm_text = f"SVM: {svm_pred} ({svm_conf:.1f}%)"
                cv2.putText(display, svm_text, (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)

            # Create confidence bar plot
            confidence_plot = self._create_confidence_plot(
                cnn_probs if cnn_probs is not None else svm_probs,
                "CNN" if cnn_probs is not None else "SVM",
            )
        else:
            cv2.putText(display, "Show your hand!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Convert back to RGB for Gradio
        output = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        return output, f"{cnn_text}\n{svm_text}", confidence_plot

    def _create_confidence_plot(self, probs, model_name):
        """Create a horizontal bar chart of class probabilities."""
        if probs is None:
            return None

        fig, ax = plt.subplots(figsize=(6, 4))

        sorted_idx = np.argsort(probs)[::-1][:5]  # Top 5
        top_names = [self.class_names[i] for i in sorted_idx]
        top_probs = probs[sorted_idx]

        colors = ["#4CAF50" if i == 0 else "#2196F3" for i in range(len(top_probs))]

        bars = ax.barh(range(len(top_names)), top_probs, color=colors, alpha=0.8)
        ax.set_yticks(range(len(top_names)))
        ax.set_yticklabels(top_names, fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_title(f"{model_name} Predictions", fontweight="bold")
        ax.invert_yaxis()

        for bar, prob in zip(bars, top_probs):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{prob:.1%}", va="center", fontsize=10)

        plt.tight_layout()

        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        img = np.asarray(buf)[:, :, :3].copy()  # RGBA -> RGB
        plt.close()

        return img


def load_gallery_images(config):
    """Load pre-generated visualization images."""
    plots_dir = config["output"]["plots_dir"]
    gallery = {}

    plot_files = {
        "PCA 2D (Raw)": "pca_2d_raw.png",
        "PCA 3D (Raw)": "pca_3d_raw.png",
        "PCA 2D (CNN)": "pca_2d_cnn.png",
        "t-SNE (Raw)": "tsne_raw.png",
        "t-SNE (CNN)": "tsne_cnn.png",
        "Explained Variance": "explained_variance.png",
        "GAN Generated Samples": "gan_generated_samples.png",
        "GAN Training Curves": "gan_training_curves.png",
        "CNN Training Curves": "cnn_training_curves.png",
        "Model Comparison": "model_comparison.png",
        "CNN Confusion Matrix": "cnn_confusion_matrix.png",
        "SVM Confusion Matrix": "svm_raw_confusion_matrix.png",
    }

    for name, fname in plot_files.items():
        path = os.path.join(plots_dir, fname)
        if os.path.exists(path):
            gallery[name] = path

    return gallery


def create_demo():
    """Create and launch the Gradio demo app."""
    recognizer = GestureRecognizer()

    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    gallery = load_gallery_images(config)

    with gr.Blocks(title="Hand Gesture Recognition") as demo:
        gr.Markdown(
            """
            #Hand Gesture Recognition
            ### CNN vs SVM | PCA Visualization | GAN Augmentation
            Real-time hand gesture classification using MediaPipe landmarks
            """
        )

        with gr.Tabs():
            # ---- Tab 1: Live Demo ----
            with gr.Tab("Live Demo"):
                gr.Markdown("**Show your hand to the webcam and see real-time predictions!**")

                with gr.Row():
                    webcam = gr.Image(sources=["webcam"], streaming=True, label="Webcam Feed")
                    confidence = gr.Image(label="Confidence Scores")

                predictions = gr.Textbox(label="Predictions", lines=2)

                webcam.stream(
                    fn=recognizer.process_frame,
                    inputs=[webcam],
                    outputs=[webcam, predictions, confidence],
                )

            # ---- Tab 2: Upload Image ----
            with gr.Tab("Upload Image"):
                gr.Markdown("**Upload an image of a hand gesture to classify it.**")

                with gr.Row():
                    upload_input = gr.Image(label="Upload Image", type="numpy")
                    upload_output = gr.Image(label="Processed Image")
                    upload_conf = gr.Image(label="Confidence Scores")

                upload_pred = gr.Textbox(label="Predictions", lines=2)
                classify_btn = gr.Button("Classify Image", variant="primary")

                classify_btn.click(
                    fn=recognizer.process_frame,
                    inputs=[upload_input],
                    outputs=[upload_output, upload_pred, upload_conf],
                )

            # ---- Tab 3: Visualizations ----
            with gr.Tab("Visualizations"):
                gr.Markdown("### PCA, t-SNE, and Training Visualizations")

                if gallery:
                    items = list(gallery.items())
                    for row_start in range(0, len(items), 3):
                        with gr.Row():
                            for name, path in items[row_start:row_start + 3]:
                                gr.Image(value=path, label=name)
                else:
                    gr.Markdown("*No visualization plots found. Train models first!*")

            # ---- Tab 4: About ----
            with gr.Tab("About"):
                gr.Markdown(
                    """
                    ## About This Project

                    This project demonstrates **image classification techniques** applied to
                    hand gesture recognition:

                    | Component | Description |
                    |-----------|-------------|
                    | **MediaPipe** | Real-time hand landmark detection (21 3D points) |
                    | **CNN** | 1D Convolutional Neural Network on landmark sequences |
                    | **SVM** | Support Vector Machine as classical ML baseline |
                    | **PCA** | Principal Component Analysis for feature visualization |
                    | **GAN** | Generative Adversarial Network for data augmentation |

                    ### Gesture Classes
                    """
                    + ", ".join([f"`{g}`" for g in recognizer.class_names])
                    + """

                    ### How It Works
                    1. **MediaPipe** detects your hand and extracts 21 3D landmarks
                    2. Landmarks are normalized (translation & scale invariant)
                    3. **CNN** classifies the gesture from the landmark sequence
                    4. **SVM** provides a classical ML comparison
                    5. **PCA/t-SNE** show how gestures cluster in feature space
                    6. **GAN** generates synthetic training data for augmentation
                    """
                )

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
