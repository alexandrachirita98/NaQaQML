from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from common.corruptions import SEEN, corrupt


def channel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std for normalization.
    The images are assumed to be in [0, 255] uint8 format. The returned mean and std are in [0, 1] float32 format.
    """
    x = images.astype(np.float32) / 255.0
    if x.ndim == 3:                      # (N, H, W) grayscale -> (N, H, W, 1)
        x = x[..., None]
    return x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))


def class_weights(labels, n_classes: int) -> torch.Tensor:
    """Compute class weights for imbalanced datasets.
    The weights are inversely proportional to the class frequencies, and normalized to sum to 1. The returned weights are in float32 format.
    """
    y = np.asarray(labels).reshape(-1)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y) / np.maximum(counts, 1) / n_classes, 0.0)
    return torch.tensor(w, dtype=torch.float32)


class MedMNISTArray(Dataset):
    """A Dataset for MedMNIST data stored in numpy arrays.
    The images are assumed to be in [0, 255] uint8 format. The labels are assumed to be in int format. The images are normalized to [0, 1]
    and then standardized using the provided mean and std. The dataset can optionally return paired clean and corrupted images for training.
    """

    def __init__(self, images, labels, mean, std, *, indices=None,
                 paired=False, train_corruptions=SEEN, seed=0):
        self.images = images
        self.labels = np.asarray(labels).reshape(-1).astype(np.int64)
        self.indices = np.arange(len(images)) if indices is None else np.asarray(indices)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
        self.paired = paired
        self.train_corruptions = tuple(train_corruptions)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.indices)

    def _to_tensor(self, hwc: np.ndarray) -> torch.Tensor:
        x = (hwc - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

    def __getitem__(self, i):
        real = int(self.indices[i])
        raw = self.images[real].astype(np.float32) / 255.0   # corrupt in [0,1],
        if raw.ndim == 2:                                    # BEFORE normalizing
            raw = raw[:, :, None]
        label = int(self.labels[real])                       # (1,) array -> int

        clean = self._to_tensor(raw)
        if not self.paired:
            return clean, label

        # Training-time corruption: random type and severity per image, from the
        # SEEN subset only, so UNSEEN stays held out for the generalization
        # claim. Test-time corruption is the frozen set written by
        # scripts/prepare_data.py, not this path.
        rng = np.random.default_rng([self.seed, real])
        name = self.train_corruptions[rng.integers(len(self.train_corruptions))]
        severity = int(rng.integers(1, 6))
        bad = self._to_tensor(corrupt(raw, name, severity, seed=self.seed, index=real))
        return clean, bad, label
