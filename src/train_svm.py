"""
SVM Training Script.

Trains SVM classifiers on:
  1. Raw normalized landmarks (baseline)
  2. CNN-extracted features (transfer approach)

Compares performance of both approaches.

Usage:
    python -m src.train_svm
"""

import json
import os
import sys

import numpy as np
import torch
import yaml

from src.data.dataset import get_numpy_splits, get_dataloaders
from src.models.cnn import HandGestureCNN
from src.models.svm import HandGestureSVM, grid_search_svm


def extract_cnn_features(model, dataloader, device):
    """Extract features from CNN's penultimate layer."""
    model.eval()
    all_features = []
    all_labels = []

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            cnn_features = model(features, extract_features=True)
            all_features.append(cnn_features.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.vstack(all_features), np.concatenate(all_labels)


def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(config["output"]["models_dir"], exist_ok=True)
    os.makedirs(config["output"]["metrics_dir"], exist_ok=True)

    csv_path = os.path.join(config["data"]["raw_dir"], "landmarks.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run data collection first.")
        sys.exit(1)

    # ============================
    # APPROACH 1: SVM on Raw Landmarks
    # ============================
    print("=" * 60)
    print("  Approach 1: SVM on Raw Normalized Landmarks")
    print("=" * 60)

    splits, label_encoder, class_names = get_numpy_splits(csv_path)

    print(f"\nGrid search for best SVM hyperparameters...")
    svm_raw, best_params, _ = grid_search_svm(
        splits["X_train"], splits["y_train"],
        cv_folds=config["svm"]["cv_folds"],
    )

    # Evaluate on test set
    results_raw = svm_raw.evaluate(splits["X_test"], splits["y_test"], class_names)
    print(f"\nSVM (Raw Landmarks) Test Accuracy: {results_raw['accuracy']:.4f}")

    # Save model
    svm_raw.save(os.path.join(config["output"]["models_dir"], "svm_raw.pkl"))

    # ============================
    # APPROACH 2: SVM on CNN Features
    # ============================
    print("\n" + "=" * 60)
    print("  Approach 2: SVM on CNN-Extracted Features")
    print("=" * 60)

    cnn_model_path = os.path.join(config["output"]["models_dir"], "cnn_best.pth")
    if not os.path.exists(cnn_model_path):
        print(f"Warning: CNN model not found at {cnn_model_path}")
        print("Skipping CNN-feature SVM. Train CNN first: python -m src.train_cnn")
        svm_cnn_results = None
    else:
        # Load trained CNN
        checkpoint = torch.load(cnn_model_path, map_location=device, weights_only=True)
        num_classes = checkpoint["num_classes"]
        cnn_model = HandGestureCNN(num_classes=num_classes).to(device)
        cnn_model.load_state_dict(checkpoint["model_state_dict"])

        # Get dataloaders for feature extraction
        dataloaders, _, _ = get_dataloaders(csv_path)

        # Extract features
        print("Extracting CNN features...")
        X_train_cnn, y_train_cnn = extract_cnn_features(cnn_model, dataloaders["train"], device)
        X_test_cnn, y_test_cnn = extract_cnn_features(cnn_model, dataloaders["test"], device)

        print(f"CNN features shape: {X_train_cnn.shape}")

        # Grid search
        print(f"\nGrid search for best SVM hyperparameters on CNN features...")
        svm_cnn, best_params_cnn, _ = grid_search_svm(
            X_train_cnn, y_train_cnn,
            cv_folds=config["svm"]["cv_folds"],
        )

        svm_cnn_results = svm_cnn.evaluate(X_test_cnn, y_test_cnn, class_names)
        print(f"\nSVM (CNN Features) Test Accuracy: {svm_cnn_results['accuracy']:.4f}")

        svm_cnn.save(os.path.join(config["output"]["models_dir"], "svm_cnn.pkl"))

    # ============================
    # Summary
    # ============================
    print("\n" + "=" * 60)
    print("  SVM Training Summary")
    print("=" * 60)
    print(f"  SVM (Raw Landmarks):  {results_raw['accuracy']:.4f}")
    if svm_cnn_results:
        print(f"  SVM (CNN Features):   {svm_cnn_results['accuracy']:.4f}")
    print("=" * 60)

    # Save metrics
    metrics = {
        "svm_raw": {
            "accuracy": results_raw["accuracy"],
            "best_params": best_params,
        },
    }
    if svm_cnn_results:
        metrics["svm_cnn"] = {
            "accuracy": svm_cnn_results["accuracy"],
            "best_params": best_params_cnn,
        }

    metrics_path = os.path.join(config["output"]["metrics_dir"], "svm_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
