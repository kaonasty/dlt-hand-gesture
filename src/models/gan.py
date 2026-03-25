"""
Conditional GAN for generating synthetic hand gesture landmarks.

Generates realistic 63-dim landmark vectors conditioned on gesture class,
used to augment training data for underrepresented classes.
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Conditional Generator: noise + class label → 63-dim landmark vector.

    The generator takes a latent noise vector concatenated with a one-hot
    class embedding and produces synthetic hand landmark coordinates.
    """

    def __init__(self, latent_dim=100, num_classes=10, output_dim=63, hidden_dim=256):
        super().__init__()

        self.label_embedding = nn.Embedding(num_classes, num_classes)

        self.net = nn.Sequential(
            nn.Linear(latent_dim + num_classes, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim * 2, output_dim),
            nn.Tanh(),  # Output in [-1, 1] range (normalized landmarks)
        )

    def forward(self, noise, labels):
        """
        Args:
            noise: (batch, latent_dim) - random noise
            labels: (batch,) - integer class labels

        Returns:
            Synthetic landmarks (batch, 63)
        """
        label_embed = self.label_embedding(labels)
        gen_input = torch.cat([noise, label_embed], dim=1)
        return self.net(gen_input)


class Discriminator(nn.Module):
    """
    Conditional Discriminator: landmarks + class label → real/fake.

    Takes landmark vectors concatenated with class embedding and outputs
    a probability of the input being real.
    """

    def __init__(self, input_dim=63, num_classes=10, hidden_dim=256):
        super().__init__()

        self.label_embedding = nn.Embedding(num_classes, num_classes)

        self.net = nn.Sequential(
            nn.Linear(input_dim + num_classes, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, landmarks, labels):
        """
        Args:
            landmarks: (batch, 63) - landmark vectors
            labels: (batch,) - integer class labels

        Returns:
            Probability of real (batch, 1)
        """
        label_embed = self.label_embedding(labels)
        disc_input = torch.cat([landmarks, label_embed], dim=1)
        return self.net(disc_input)


class ConditionalGAN(nn.Module):
    """Wrapper combining Generator and Discriminator."""

    def __init__(self, latent_dim=100, num_classes=10, data_dim=63, hidden_dim=256):
        super().__init__()
        self.generator = Generator(latent_dim, num_classes, data_dim, hidden_dim)
        self.discriminator = Discriminator(data_dim, num_classes, hidden_dim)
        self.latent_dim = latent_dim
        self.num_classes = num_classes

    def generate(self, num_samples, class_label, device="cpu"):
        """
        Generate synthetic landmark samples for a specific class.

        Args:
            num_samples: number of samples to generate
            class_label: integer class label
            device: torch device

        Returns:
            Synthetic landmarks tensor (num_samples, 63)
        """
        self.generator.eval()
        with torch.no_grad():
            noise = torch.randn(num_samples, self.latent_dim, device=device)
            labels = torch.full((num_samples,), class_label, dtype=torch.long, device=device)
            fake_data = self.generator(noise, labels)
        return fake_data
