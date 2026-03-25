"""
Model Evaluation & Comparison Script.

Evaluates CNN, SVM (raw), and SVM (CNN features) on the test set.
Generates confusion matrices, classification reports, and comparison charts.

Usage:
    python -m src.evaluate
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data.dataset import get_dataloaders, get_numpy_splits
from src.models.cnn import HandGestureCNN
from src.models.svm import HandGestureSVM


def evaluate_cnn(model, dataloader, device):
    """Evaluate CNN on dataloader, return predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            outputs = model(features)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(cm, class_names, title, save_path):
    """Plot a styled confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_comparison_chart(results, save_path):
    """Plot side-by-side model comparison bar chart."""
    models = list(results.keys())
    metrics_list = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(labels))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    for i, model_name in enumerate(models):
        values = [results[model_name].get(m, 0) for m in metrics_list]
        bars = ax.bar(x + i * width, values, width, label=model_name,
                      color=colors[i % len(colors)], alpha=0.8)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_comparison(results, class_names, save_path):
    """Plot per-class F1 score comparison across models."""
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(class_names))
    width = 0.8 / len(results)
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    for i, (model_name, res) in enumerate(results.items()):
        f1_scores = res.get("per_class_f1", [0] * len(class_names))
        ax.bar(x + i * width, f1_scores, width, label=model_name,
               color=colors[i % len(colors)], alpha=0.8)

    ax.set_ylabel("F1-Score", fontsize=12)
    ax.set_title("Per-Class F1-Score Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plots_dir = config["output"]["plots_dir"]
    metrics_dir = config["output"]["metrics_dir"]
    models_dir = config["output"]["models_dir"]
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    csv_path = os.path.join(config["data"]["raw_dir"], "landmarks.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        sys.exit(1)

    dataloaders, label_encoder, class_names = get_dataloaders(csv_path)
    splits, _, _ = get_numpy_splits(csv_path)

    results = {}

    # ---- Evaluate CNN ----
    cnn_path = os.path.join(models_dir, "cnn_best.pth")
    if os.path.exists(cnn_path):
        print("Evaluating CNN...")
        checkpoint = torch.load(cnn_path, map_location=device, weights_only=True)
        cnn = HandGestureCNN(num_classes=checkpoint["num_classes"]).to(device)
        cnn.load_state_dict(checkpoint["model_state_dict"])

        preds, labels = evaluate_cnn(cnn, dataloaders["test"], device)
        report = classification_report(labels, preds, target_names=class_names, output_dict=True)
        cm = confusion_matrix(labels, preds)

        results["CNN"] = {
            "accuracy": accuracy_score(labels, preds),
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class_f1": [report[c]["f1-score"] for c in class_names],
        }

        plot_confusion_matrix(cm, class_names, "CNN Confusion Matrix",
                              os.path.join(plots_dir, "cnn_confusion_matrix.png"))
        print(f"  CNN Accuracy: {results['CNN']['accuracy']:.4f}")
    else:
        print("CNN model not found, skipping.")

    # ---- Evaluate SVM (Raw) ----
    svm_raw_path = os.path.join(models_dir, "svm_raw.pkl")
    if os.path.exists(svm_raw_path):
        print("Evaluating SVM (Raw Landmarks)...")
        svm_raw = HandGestureSVM()
        svm_raw.load(svm_raw_path)

        res = svm_raw.evaluate(splits["X_test"], splits["y_test"], class_names)
        report = classification_report(splits["y_test"], res["y_pred"],
                                        target_names=class_names, output_dict=True)

        results["SVM (Raw)"] = {
            "accuracy": res["accuracy"],
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class_f1": [report[c]["f1-score"] for c in class_names],
        }

        plot_confusion_matrix(res["confusion_matrix"], class_names,
                              "SVM (Raw Landmarks) Confusion Matrix",
                              os.path.join(plots_dir, "svm_raw_confusion_matrix.png"))
        print(f"  SVM (Raw) Accuracy: {results['SVM (Raw)']['accuracy']:.4f}")
    else:
        print("SVM (Raw) model not found, skipping.")

    # ---- Evaluate SVM (CNN Features) ----
    svm_cnn_path = os.path.join(models_dir, "svm_cnn.pkl")
    if os.path.exists(svm_cnn_path) and os.path.exists(cnn_path):
        print("Evaluating SVM (CNN Features)...")
        from src.train_svm import extract_cnn_features

        svm_cnn = HandGestureSVM()
        svm_cnn.load(svm_cnn_path)

        X_test_cnn, y_test_cnn = extract_cnn_features(cnn, dataloaders["test"], device)
        res_cnn = svm_cnn.evaluate(X_test_cnn, y_test_cnn, class_names)
        report = classification_report(y_test_cnn, res_cnn["y_pred"],
                                        target_names=class_names, output_dict=True)

        results["SVM (CNN)"] = {
            "accuracy": res_cnn["accuracy"],
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class_f1": [report[c]["f1-score"] for c in class_names],
        }

        plot_confusion_matrix(res_cnn["confusion_matrix"], class_names,
                              "SVM (CNN Features) Confusion Matrix",
                              os.path.join(plots_dir, "svm_cnn_confusion_matrix.png"))
        print(f"  SVM (CNN) Accuracy: {results['SVM (CNN)']['accuracy']:.4f}")
    else:
        print("SVM (CNN) model not found, skipping.")

    # ---- Comparison Plots ----
    if len(results) >= 2:
        print("\nGenerating comparison plots...")
        plot_comparison_chart(results, os.path.join(plots_dir, "model_comparison.png"))
        plot_per_class_comparison(results, class_names,
                                  os.path.join(plots_dir, "per_class_f1_comparison.png"))

    # ---- Save All Results ----
    # Convert numpy types for JSON serialization
    serializable = {}
    for model_name, res in results.items():
        serializable[model_name] = {
            k: float(v) if isinstance(v, (np.floating, float)) else
               [float(x) for x in v] if isinstance(v, list) else v
            for k, v in res.items()
        }

    results_path = os.path.join(metrics_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    for model_name, res in results.items():
        print(f"  {model_name:20s} | Acc: {res['accuracy']:.4f} | F1: {res['macro_f1']:.4f}")
    print("=" * 60)
    print(f"\nResults saved to {results_path}")
    print(f"Plots saved to {plots_dir}/")


if __name__ == "__main__":
    main()
