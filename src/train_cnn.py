"""
CNN Training Script.

Trains the 1D-CNN model on hand gesture landmark data with early stopping,
learning rate scheduling, and checkpoint saving.

Usage:
    python -m src.train_cnn
"""

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.models.cnn import HandGestureCNN


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for features, labels in dataloader:
        features, labels = features.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in dataloader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * features.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def plot_training_curves(history, save_path):
    """Plot and save training/validation curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(history["train_loss"], label="Train", linewidth=2)
    ax1.plot(history["val_loss"], label="Validation", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(history["train_acc"], label="Train", linewidth=2)
    ax2.plot(history["val_acc"], label="Validation", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


def main():
    # Load config
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output dirs
    os.makedirs(config["output"]["models_dir"], exist_ok=True)
    os.makedirs(config["output"]["plots_dir"], exist_ok=True)
    os.makedirs(config["output"]["metrics_dir"], exist_ok=True)

    # Load data
    csv_path = os.path.join(config["data"]["raw_dir"], "landmarks.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run data collection first:")
        print("  python -m src.data.collect")
        sys.exit(1)

    dataloaders, label_encoder, class_names = get_dataloaders(csv_path)

    # Create model
    num_classes = len(class_names)
    model = HandGestureCNN(
        num_classes=num_classes,
        dropout=config["cnn"]["dropout"],
    ).to(device)

    print(f"\nModel: HandGestureCNN ({sum(p.numel() for p in model.parameters()):,} parameters)")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["cnn"]["learning_rate"])
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config["cnn"]["scheduler_step"],
        gamma=config["cnn"]["scheduler_gamma"],
    )

    # Training loop with early stopping
    epochs = config["cnn"]["epochs"]
    patience = config["cnn"]["patience"]
    best_val_acc = 0
    patience_counter = 0

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\nTraining for up to {epochs} epochs (patience={patience})...")
    print("-" * 60)

    start_time = time.time()

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, dataloaders["train"], criterion, optimizer, device)
        val_loss, val_acc = validate(model, dataloaders["val"], criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {lr:.6f}")

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            model_path = os.path.join(config["output"]["models_dir"], "cnn_best.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "class_names": class_names,
                "epoch": epoch,
                "val_acc": val_acc,
            }, model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"Training completed in {elapsed:.1f}s")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    # Test evaluation
    test_loss, test_acc = validate(model, dataloaders["test"], criterion, device)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save plots
    plot_path = os.path.join(config["output"]["plots_dir"], "cnn_training_curves.png")
    plot_training_curves(history, plot_path)

    # Save metrics
    metrics = {
        "best_val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "epochs_trained": len(history["train_loss"]),
        "training_time_seconds": elapsed,
    }
    metrics_path = os.path.join(config["output"]["metrics_dir"], "cnn_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
