"""
CNN Model for hand gesture classification.

1D-CNN that processes 21 landmarks × 3 coordinates = 63 features.
Supports both classification and feature extraction modes.
"""

import torch
import torch.nn as nn


class HandGestureCNN(nn.Module):
    """
    1D-CNN for hand gesture classification from landmark data.

    Architecture:
        Input (63,) → Reshape (21, 3) → Conv1D layers → FC layers → Output (num_classes)

    The 21 landmarks are treated as a sequence of 3-channel features,
    allowing 1D convolution to learn spatial patterns across landmarks.
    """

    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()

        # Conv1D layers: input shape (batch, 3, 21) - 3 channels (x,y,z), 21 sequence length
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv1d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Block 2
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 21 -> 10
            nn.Dropout(dropout),

            # Block 3
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 10 -> 5
            nn.Dropout(dropout),
        )

        # FC layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(128 * 5, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x, extract_features=False):
        """
        Forward pass.

        Args:
            x: tensor of shape (batch, 63)
            extract_features: if True, return 128-dim feature vector instead of logits

        Returns:
            logits (batch, num_classes) or features (batch, 128)
        """
        # Reshape: (batch, 63) → (batch, 21, 3) → (batch, 3, 21) for Conv1D
        batch_size = x.shape[0]
        x = x.view(batch_size, 21, 3).permute(0, 2, 1)

        # Conv layers
        x = self.conv_layers(x)

        # Flatten
        x = x.view(batch_size, -1)

        # FC feature extraction
        features = self.feature_extractor(x)

        if extract_features:
            return features

        # Classification
        return self.classifier(features)

    def get_feature_dim(self):
        """Return the dimensionality of extracted features."""
        return 128


class SimpleMLP(nn.Module):
    """
    Simple MLP baseline for comparison.

    Input (63) → Hidden layers → Output (num_classes)
    """

    def __init__(self, num_classes=10, hidden_dims=None, dropout=0.3):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        layers = []
        input_dim = 63
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            input_dim = h_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dims[-1], num_classes)

    def forward(self, x, extract_features=False):
        features = self.feature_extractor(x)
        if extract_features:
            return features
        return self.classifier(features)
