from __future__ import annotations

import torch
import torch.nn as nn

from .config import QCNNConfig


class HybridQCNN(nn.Module):

    def __init__(self, in_channels: int, n_classes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.features = self._feature_layers(in_channels)
        self.classifier = nn.Linear(QCNNConfig.N_QUBITS, n_classes)          # 4 -> 7
        self.pre_net = nn.Linear(QCNNConfig.flat_features(), QCNNConfig.N_QUBITS)
        self.q_weights = nn.Parameter(
            torch.empty(QCNNConfig.DEPTH, QCNNConfig.N_QUBITS).uniform_(0, 2 * torch.pi)
        )


    @staticmethod
    def _feature_layers(in_channels: int) -> nn.Sequential:
        # First classical convolutional layer: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
        # In: 28 × 28 × 3. Out: 14 × 14 × 8. 
        return nn.Sequential(
            nn.Conv2d(in_channels, QCNNConfig.CONV1_CHANNELS,
                    kernel_size=QCNNConfig.KERNEL_SIZE, padding=QCNNConfig.PADDING),
            nn.BatchNorm2d(QCNNConfig.CONV1_CHANNELS),
            nn.ReLU(),
            nn.MaxPool2d(QCNNConfig.POOL_SIZE),
        # Second classical convolutional layer
        # In: 14 × 14 × 8. Out: 7 × 7 × 16.
            nn.Conv2d(QCNNConfig.CONV1_CHANNELS, QCNNConfig.CONV2_CHANNELS,
                    kernel_size=QCNNConfig.KERNEL_SIZE, padding=QCNNConfig.PADDING),
            nn.BatchNorm2d(QCNNConfig.CONV2_CHANNELS),
            nn.ReLU(),
            nn.MaxPool2d(QCNNConfig.POOL_SIZE),
        )

    # The squash function is used to normalize the output of the quantum circuit to be in the range [-π, π].
    @staticmethod
    def _squash(pre_out: torch.Tensor) -> torch.Tensor:
        return torch.pi * torch.tanh(pre_out)

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def _quantum_features(self, angles: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self._extract_features(x)
        angles = self._squash(self.pre_net(features))
        return self.classifier(self._quantum_features(angles))
