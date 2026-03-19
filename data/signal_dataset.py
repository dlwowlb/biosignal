"""
PyTorch Dataset and DataLoader for ECG/PPG signals.
Supports augmentation, multi-lead ECG, and contrastive pair generation.
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import Optional, Tuple

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.augmentation import SignalAugmentation


class BioSignalDataset(Dataset):
    """
    ECG Dataset for pre-training and fine-tuning.
    """

    def __init__(
        self,
        signals: np.ndarray,
        labels: Optional[np.ndarray] = None,
        augmentation: Optional[SignalAugmentation] = None,
        mode: str = "supervised",
        sample_rate: int = 500,
        normalize: bool = True,
    ):
        self.signals = signals.astype(np.float32)
        self.labels = labels
        self.augmentation = augmentation
        self.mode = mode
        self.sample_rate = sample_rate
        self.normalize = normalize

        if normalize:
            self._normalize_signals()

    def _normalize_signals(self):
        for i in range(len(self.signals)):
            mean = self.signals[i].mean()
            std = self.signals[i].std() + 1e-8
            self.signals[i] = (self.signals[i] - mean) / std

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx].copy()

        if self.mode == "pretrain":
            if self.augmentation:
                signal = self.augmentation(signal, self.sample_rate)
            return {"signal": torch.from_numpy(signal).float()}

        else:  # supervised
            if self.augmentation:
                signal = self.augmentation(signal, self.sample_rate)
            label = self.labels[idx] if self.labels is not None else 0
            return {
                "signal": torch.from_numpy(signal).float(),
                "label": torch.tensor(label, dtype=torch.long),
            }

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency class weights for imbalanced datasets."""
        if self.labels is None:
            return None
        classes, counts = np.unique(self.labels, return_counts=True)
        weights = 1.0 / counts
        weights = weights / weights.sum()
        sample_weights = weights[self.labels]
        return torch.from_numpy(sample_weights).float()


def create_dataloaders(
    signals: np.ndarray,
    labels: np.ndarray,
    augmentation_config=None,
    batch_size: int = 32,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = -1,
    mode: str = "supervised",
    sample_rate: int = 500,
    balanced_sampling: bool = True,
    device: str = "auto",
    label_ratio: float = 1.0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders.
    label_ratio: train 데이터의 비율 (0~1). val/test는 항상 전체 사용.
    """
    import os

    N = len(signals)
    indices = np.random.permutation(N)

    n_test = int(N * test_ratio)
    n_val = int(N * val_ratio)
    n_train = N - n_test - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    # Label efficiency: train 데이터 일부만 사용
    if label_ratio < 1.0:
        n_use = max(int(len(train_idx) * label_ratio), 1)
        train_idx = train_idx[:n_use]
        print(f"  Label efficiency: using {n_use}/{n_train} train samples ({label_ratio:.0%})")

    aug = SignalAugmentation(augmentation_config) if augmentation_config else SignalAugmentation()

    train_dataset = BioSignalDataset(
        signals[train_idx], labels[train_idx],
        augmentation=aug, mode=mode, sample_rate=sample_rate,
    )
    val_dataset = BioSignalDataset(
        signals[val_idx], labels[val_idx],
        augmentation=None, mode=mode, sample_rate=sample_rate,
    )
    test_dataset = BioSignalDataset(
        signals[test_idx], labels[test_idx],
        augmentation=None, mode=mode, sample_rate=sample_rate,
    )

    # ── Auto-detect optimal DataLoader settings ──
    if device == "auto":
        import torch
        is_cuda = torch.cuda.is_available()
    else:
        is_cuda = device != "cpu"

    if num_workers == -1:
        n_cpu = os.cpu_count() or 4
        num_workers = min(n_cpu // 2, 8) if is_cuda else 0
        if N < 1000:
            num_workers = min(num_workers, 2)

    pin_memory = is_cuda
    persistent = num_workers > 0
    prefetch = 3 if num_workers > 0 else None

    # Balanced sampling for training
    train_sampler = None
    if balanced_sampling and mode == "supervised":
        weights = train_dataset.get_class_weights()
        if weights is not None:
            train_sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=True, persistent_workers=persistent,
        prefetch_factor=prefetch,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent, prefetch_factor=prefetch,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent, prefetch_factor=prefetch,
    )

    return train_loader, val_loader, test_loader