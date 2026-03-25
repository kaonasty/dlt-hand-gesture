"""
GAN Training Script.

Trains a Conditional GAN to generate synthetic hand gesture landmarks.
Generates samples during training for visual inspection.

Usage:
    python -m src.train_gan
"""

import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.models.gan import ConditionalGAN


def train_gan(gan, dataloader, config, device, class_names):
    """Train the GAN."""
    latent_dim = config["gan"]["latent_dim"]
    epochs = config["gan"]["epochs"]
    lr_g = config["gan"]["learning_rate_g"]
    lr_d = config["gan"]["learning_rate_d"]
    beta1 = config["gan"]["beta1"]
    label_smoothing = config["gan"]["label_smoothing"]

    criterion = nn.BCELoss()
    optimizer_G = optim.Adam(gan.generator.parameters(), lr=lr_g, betas=(beta1, 0.999))
    optimizer_D = optim.Adam(gan.discriminator.parameters(), lr=lr_d, betas=(beta1, 0.999))

    history = {"d_loss": [], "g_loss": [], "d_real_acc": [], "d_fake_acc": []}

    print(f"\nTraining GAN for {epochs} epochs...")
    print("-" * 60)

    start_time = time.time()

    for epoch in range(epochs):
        epoch_d_loss = 0
        epoch_g_loss = 0
        epoch_d_real = 0
        epoch_d_fake = 0
        n_batches = 0

        for real_data, real_labels in dataloader:
            batch_size = real_data.size(0)
            real_data = real_data.to(device)
            real_labels = real_labels.to(device)

            # Labels with smoothing
            real_target = torch.full((batch_size, 1), 1.0 - label_smoothing, device=device)
            fake_target = torch.full((batch_size, 1), 0.0, device=device)

            # ---- Train Discriminator ----
            optimizer_D.zero_grad()

            # Real samples
            real_pred = gan.discriminator(real_data, real_labels)
            d_loss_real = criterion(real_pred, real_target)

            # Fake samples
            noise = torch.randn(batch_size, latent_dim, device=device)
            fake_labels = torch.randint(0, gan.num_classes, (batch_size,), device=device)
            fake_data = gan.generator(noise, fake_labels)
            fake_pred = gan.discriminator(fake_data.detach(), fake_labels)
            d_loss_fake = criterion(fake_pred, fake_target)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()

            # ---- Train Generator ----
            optimizer_G.zero_grad()

            noise = torch.randn(batch_size, latent_dim, device=device)
            gen_labels = torch.randint(0, gan.num_classes, (batch_size,), device=device)
            gen_data = gan.generator(noise, gen_labels)
            gen_pred = gan.discriminator(gen_data, gen_labels)
            g_loss = criterion(gen_pred, real_target)  # Generator wants D to say "real"

            g_loss.backward()
            optimizer_G.step()

            # Track metrics
            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            epoch_d_real += (real_pred > 0.5).float().mean().item()
            epoch_d_fake += (fake_pred < 0.5).float().mean().item()
            n_batches += 1

        # Epoch averages
        avg_d_loss = epoch_d_loss / n_batches
        avg_g_loss = epoch_g_loss / n_batches
        avg_d_real = epoch_d_real / n_batches
        avg_d_fake = epoch_d_fake / n_batches

        history["d_loss"].append(avg_d_loss)
        history["g_loss"].append(avg_g_loss)
        history["d_real_acc"].append(avg_d_real)
        history["d_fake_acc"].append(avg_d_fake)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d}/{epochs} | "
                  f"D Loss: {avg_d_loss:.4f} | G Loss: {avg_g_loss:.4f} | "
                  f"D(real): {avg_d_real:.3f} | D(fake): {avg_d_fake:.3f}")

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"GAN training completed in {elapsed:.1f}s")

    return history


def generate_synthetic_data(gan, num_per_class, num_classes, device):
    """Generate synthetic landmark data for all classes."""
    all_data = []
    all_labels = []

    for class_idx in range(num_classes):
        fake = gan.generate(num_per_class, class_idx, device)
        all_data.append(fake.cpu().numpy())
        all_labels.extend([class_idx] * num_per_class)

    return np.vstack(all_data), np.array(all_labels)


def plot_gan_training(history, save_path):
    """Plot GAN training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Losses
    ax1.plot(history["d_loss"], label="Discriminator", linewidth=2, alpha=0.8)
    ax1.plot(history["g_loss"], label="Generator", linewidth=2, alpha=0.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("GAN Losses")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Discriminator accuracy
    ax2.plot(history["d_real_acc"], label="D(real) → 1", linewidth=2, alpha=0.8)
    ax2.plot(history["d_fake_acc"], label="D(fake) → 0", linewidth=2, alpha=0.8)
    ax2.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Discriminator Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"GAN training curves saved to {save_path}")


def visualize_generated_samples(gan, class_names, device, save_path):
    """Visualize generated landmarks as 2D hand plots."""
    num_classes = len(class_names)
    cols = min(5, num_classes)
    rows = (num_classes + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1:
        axes = [axes] if cols == 1 else axes
    axes_flat = np.array(axes).flatten()

    # MediaPipe hand connections for visualization
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),       # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),# Ring
        (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
        (5, 9), (9, 13), (13, 17),             # Palm
    ]

    for idx in range(num_classes):
        ax = axes_flat[idx]

        # Generate one sample
        sample = gan.generate(1, idx, device).cpu().numpy().reshape(21, 3)
        x_coords = sample[:, 0]
        y_coords = -sample[:, 1]  # Invert y for display

        # Draw connections
        for start, end in connections:
            ax.plot([x_coords[start], x_coords[end]],
                   [y_coords[start], y_coords[end]],
                   "b-", alpha=0.5, linewidth=1.5)

        # Draw landmarks
        ax.scatter(x_coords, y_coords, c="red", s=30, zorder=5)
        ax.set_title(class_names[idx], fontsize=12)
        ax.set_aspect("equal")
        ax.axis("off")

    # Hide unused axes
    for idx in range(num_classes, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.suptitle("GAN Generated Hand Landmarks", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Generated samples visualization saved to {save_path}")


def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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
    num_classes = len(class_names)

    # Create GAN
    gan = ConditionalGAN(
        latent_dim=config["gan"]["latent_dim"],
        num_classes=num_classes,
        data_dim=config["data"]["input_dim"],
        hidden_dim=config["gan"]["hidden_dim"],
    ).to(device)

    g_params = sum(p.numel() for p in gan.generator.parameters())
    d_params = sum(p.numel() for p in gan.discriminator.parameters())
    print(f"Generator: {g_params:,} params | Discriminator: {d_params:,} params")

    # Train
    history = train_gan(gan, dataloaders["train"], config, device, class_names)

    # Save model
    model_path = os.path.join(config["output"]["models_dir"], "gan.pth")
    torch.save({
        "generator_state_dict": gan.generator.state_dict(),
        "discriminator_state_dict": gan.discriminator.state_dict(),
        "num_classes": num_classes,
        "class_names": class_names,
        "latent_dim": config["gan"]["latent_dim"],
    }, model_path)
    print(f"GAN model saved to {model_path}")

    # Plot training curves
    plot_path = os.path.join(config["output"]["plots_dir"], "gan_training_curves.png")
    plot_gan_training(history, plot_path)

    # Visualize generated samples
    vis_path = os.path.join(config["output"]["plots_dir"], "gan_generated_samples.png")
    visualize_generated_samples(gan, class_names, device, vis_path)

    # Generate synthetic dataset
    num_synthetic = config["gan"]["num_synthetic_per_class"]
    synthetic_data, synthetic_labels = generate_synthetic_data(
        gan, num_synthetic, num_classes, device
    )

    # Save synthetic data
    import pandas as pd
    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    df = pd.DataFrame(synthetic_data, columns=header)
    df["label"] = label_encoder.inverse_transform(synthetic_labels)
    synthetic_path = os.path.join(config["data"]["raw_dir"], "synthetic_landmarks.csv")
    df.to_csv(synthetic_path, index=False)
    print(f"Synthetic data saved to {synthetic_path} ({len(df)} samples)")


if __name__ == "__main__":
    main()
