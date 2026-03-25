"""
PCA & t-SNE Visualization Module.

Reduces hand gesture landmark features to 2D/3D for visualization.
Works with both raw landmarks and CNN-extracted features.

Usage:
    python -m src.visualization.pca
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import torch
from src.data.dataset import get_numpy_splits, get_dataloaders
from src.models.cnn import HandGestureCNN


def plot_pca_2d(features, labels, class_names, title, save_path):
    """Create a 2D PCA scatter plot."""
    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(features)

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    for i, name in enumerate(class_names):
        mask = labels == i
        ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[colors[i]], label=name, alpha=0.6, s=40, edgecolors="white", linewidth=0.5)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"PCA 2D plot saved to {save_path}")

    return pca


def plot_pca_3d(features, labels, class_names, title, save_path):
    """Create a 3D PCA scatter plot."""
    pca = PCA(n_components=3)
    features_3d = pca.fit_transform(features)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    for i, name in enumerate(class_names):
        mask = labels == i
        ax.scatter(features_3d[mask, 0], features_3d[mask, 1], features_3d[mask, 2],
                   c=[colors[i]], label=name, alpha=0.6, s=30)

    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.set_zlabel(f"PC3 ({var[2]:.1%})")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.15, 1), loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"PCA 3D plot saved to {save_path}")

    return pca


def plot_tsne(features, labels, class_names, title, save_path, perplexity=30):
    """Create a t-SNE scatter plot."""
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    features_2d = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    for i, name in enumerate(class_names):
        mask = labels == i
        ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[colors[i]], label=name, alpha=0.6, s=40, edgecolors="white", linewidth=0.5)

    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"t-SNE plot saved to {save_path}")


def plot_explained_variance(features, save_path, max_components=20):
    """Plot cumulative explained variance ratio."""
    n_components = min(max_components, features.shape[1])
    pca = PCA(n_components=n_components)
    pca.fit(features)

    cumulative_var = np.cumsum(pca.explained_variance_ratio_)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Individual variance
    ax1.bar(range(1, n_components + 1), pca.explained_variance_ratio_,
            alpha=0.7, color="#2196F3")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance Ratio")
    ax1.set_title("Individual Explained Variance")
    ax1.grid(axis="y", alpha=0.3)

    # Cumulative variance
    ax2.plot(range(1, n_components + 1), cumulative_var,
             "o-", linewidth=2, color="#4CAF50", markersize=6)
    ax2.axhline(y=0.95, color="red", linestyle="--", alpha=0.7, label="95% threshold")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Explained Variance")
    ax2.set_title("Cumulative Explained Variance")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Explained variance plot saved to {save_path}")


def main():
    """Generate all PCA/t-SNE visualizations."""
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plots_dir = config["output"]["plots_dir"]
    os.makedirs(plots_dir, exist_ok=True)

    csv_path = os.path.join(config["data"]["raw_dir"], "landmarks.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        sys.exit(1)

    splits, _, class_names = get_numpy_splits(csv_path)

    # ---- Raw Landmarks PCA/t-SNE ----
    print("Generating PCA/t-SNE on raw landmarks...")
    X_all = np.vstack([splits["X_train"], splits["X_val"], splits["X_test"]])
    y_all = np.concatenate([splits["y_train"], splits["y_val"], splits["y_test"]])

    plot_pca_2d(X_all, y_all, class_names,
                "PCA of Raw Hand Landmarks",
                os.path.join(plots_dir, "pca_2d_raw.png"))

    plot_pca_3d(X_all, y_all, class_names,
                "PCA 3D of Raw Hand Landmarks",
                os.path.join(plots_dir, "pca_3d_raw.png"))

    plot_explained_variance(X_all, os.path.join(plots_dir, "explained_variance.png"))

    if config["pca"].get("plot_tsne", True):
        plot_tsne(X_all, y_all, class_names,
                  "t-SNE of Raw Hand Landmarks",
                  os.path.join(plots_dir, "tsne_raw.png"),
                  perplexity=config["pca"]["tsne_perplexity"])

    # ---- CNN Features PCA/t-SNE ----
    cnn_path = os.path.join(config["output"]["models_dir"], "cnn_best.pth")
    if os.path.exists(cnn_path):
        print("\nGenerating PCA/t-SNE on CNN features...")
        checkpoint = torch.load(cnn_path, map_location=device, weights_only=True)
        cnn = HandGestureCNN(num_classes=checkpoint["num_classes"]).to(device)
        cnn.load_state_dict(checkpoint["model_state_dict"])

        dataloaders, _, _ = get_dataloaders(csv_path)

        # Extract all features
        cnn.eval()
        all_feats, all_labels = [], []
        with torch.no_grad():
            for dl_name in ["train", "val", "test"]:
                for feats, labs in dataloaders[dl_name]:
                    cnn_feats = cnn(feats.to(device), extract_features=True)
                    all_feats.append(cnn_feats.cpu().numpy())
                    all_labels.append(labs.numpy())

        X_cnn = np.vstack(all_feats)
        y_cnn = np.concatenate(all_labels)

        plot_pca_2d(X_cnn, y_cnn, class_names,
                    "PCA of CNN-Extracted Features",
                    os.path.join(plots_dir, "pca_2d_cnn.png"))

        if config["pca"].get("plot_tsne", True):
            plot_tsne(X_cnn, y_cnn, class_names,
                      "t-SNE of CNN-Extracted Features",
                      os.path.join(plots_dir, "tsne_cnn.png"),
                      perplexity=config["pca"]["tsne_perplexity"])

    print("\nAll visualizations generated!")


if __name__ == "__main__":
    main()
