"""
MIMIC-BP Dataset Loader — ECG-PPG 쌍 로드.

데이터 형식 (read_data.py 기반):
  datasets/mimic_bp/
    ecg/{patient}_ecg.npy       shape: (30, 3750)  @ 125Hz
    ppg/{patient}_ppg.npy       shape: (30, 3750)  @ 125Hz
    abp/{patient}_abp.npy       shape: (30, 3750)  @ 125Hz
    labels/{patient}_labels.npy shape: (30, 2)     [SBP, DBP] mmHg

각 segment = 30초 @ 125Hz = 3750 samples.
한 환자당 30 segments.

ECG: 3750 samples → (1, 3750), patch_size=50 → 75 patches
PPG: 3750 samples → (1, 3750), patch_size=50 → 75 patches
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple


class MIMICBPDataset(Dataset):
    """
    MIMIC-BP ECG-PPG-ABP 동시기록 데이터셋.

    __getitem__ returns:
        ecg:   (1, 3750) float32  — single-lead ECG
        ppg:   (1, 3750) float32  — PPG
        sbp:   scalar float32     — systolic BP (mmHg)
        dbp:   scalar float32     — diastolic BP (mmHg)
    """

    def __init__(
        self,
        data_dir: str,
        subject_list: List[str],
        normalize: bool = True,
        augment: bool = False,
        noise_std: float = 0.02,
    ):
        """
        Args:
            data_dir:     Path to datasets/mimic_bp/
            subject_list: List of patient IDs (e.g. ['p000188', ...])
            normalize:    Z-normalize ECG and PPG per segment
            augment:      Add Gaussian noise to both signals
            noise_std:    Noise standard deviation (fraction of signal std)
        """
        self.data_dir = data_dir
        self.normalize = normalize
        self.augment = augment
        self.noise_std = noise_std

        # Flatten: (subject, segment_idx) → flat index
        self.samples: List[Tuple[str, int]] = []
        self.ecg_cache = {}
        self.ppg_cache = {}
        self.abp_cache = {}
        self.labels_cache = {}

        self._load_all(subject_list)

    def _load_all(self, subject_list: List[str]):
        missing = []
        for pid in subject_list:
            ecg_path = os.path.join(self.data_dir, "ecg", f"{pid}_ecg.npy")
            ppg_path = os.path.join(self.data_dir, "ppg", f"{pid}_ppg.npy")
            abp_path = os.path.join(self.data_dir, "abp", f"{pid}_abp.npy")
            lbl_path = os.path.join(self.data_dir, "labels", f"{pid}_labels.npy")

            if not (os.path.exists(ecg_path) and os.path.exists(ppg_path) and os.path.exists(lbl_path)):
                missing.append(pid)
                continue

            ecg = np.load(ecg_path).astype(np.float32)    # (30, 3750)
            ppg = np.load(ppg_path).astype(np.float32)    # (30, 3750)
            labels = np.load(lbl_path).astype(np.float32) # (30, 2)

            assert ecg.shape == (30, 3750), f"{pid} ECG shape mismatch: {ecg.shape}"
            assert ppg.shape == (30, 3750), f"{pid} PPG shape mismatch: {ppg.shape}"
            assert labels.shape == (30, 2),  f"{pid} labels shape mismatch: {labels.shape}"

            self.ecg_cache[pid] = ecg
            self.ppg_cache[pid] = ppg
            self.labels_cache[pid] = labels

            # ABP waveform (optional)
            if os.path.exists(abp_path):
                abp = np.load(abp_path).astype(np.float32)  # (30, 3750)
                self.abp_cache[pid] = abp

            for seg_idx in range(30):
                # Filter out invalid BP values (NaN comparisons return False, so check explicitly)
                sbp, dbp = labels[seg_idx]
                if np.isnan(sbp) or np.isnan(dbp):
                    continue
                if sbp < 50 or sbp > 250 or dbp < 20 or dbp > 150:
                    continue
                # Filter out segments with NaN/inf in signals
                if not np.isfinite(ecg[seg_idx]).all() or not np.isfinite(ppg[seg_idx]).all():
                    continue
                self.samples.append((pid, seg_idx))

        if missing:
            print(f"  [MIMICBPDataset] Warning: {len(missing)} subjects not found, skipped.")

        print(f"  [MIMICBPDataset] Loaded {len(self.samples)} segments "
              f"from {len(self.ecg_cache)} subjects")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        pid, seg_idx = self.samples[idx]

        ecg = self.ecg_cache[pid][seg_idx].copy()   # (3750,)
        ppg = self.ppg_cache[pid][seg_idx].copy()   # (3750,)
        sbp, dbp = self.labels_cache[pid][seg_idx]

        # ABP waveform (있으면 로드)
        abp = self.abp_cache[pid][seg_idx].copy() if pid in self.abp_cache else None

        # Z-normalize per segment (ABP는 절대 스케일 보존 — BP 크기 정보 유지)
        if self.normalize:
            ecg = _znorm(ecg)
            ppg = _znorm(ppg)

        # Augmentation: Gaussian noise
        if self.augment:
            ecg = ecg + np.random.randn(*ecg.shape).astype(np.float32) * self.noise_std
            ppg = ppg + np.random.randn(*ppg.shape).astype(np.float32) * self.noise_std
            if abp is not None:
                abp = abp + np.random.randn(*abp.shape).astype(np.float32) * self.noise_std

        # (3750,) → (1, 3750)
        ecg = ecg[np.newaxis, :]
        ppg = ppg[np.newaxis, :]

        result = {
            "ecg":     torch.from_numpy(ecg),
            "ppg":     torch.from_numpy(ppg),
            "sbp":     torch.tensor(sbp, dtype=torch.float32),
            "dbp":     torch.tensor(dbp, dtype=torch.float32),
            "subject": pid,
            "seg_idx": seg_idx,
        }
        if abp is not None:
            result["abp"] = torch.from_numpy(abp[np.newaxis, :])  # (1, 3750)
        return result


def _znorm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (x - x.mean()) / (x.std() + eps)


def load_subject_list(txt_path: str) -> List[str]:
    """subjects.txt 읽기 — 공백/줄바꿈/콤마 구분 모두 지원."""
    with open(txt_path, "r") as f:
        content = f.read()
    # 콤마, 공백, 줄바꿈 모두 구분자로 처리
    import re
    subjects = re.split(r"[,\s]+", content.strip())
    subjects = [s.strip().strip("'\"") for s in subjects if s.strip()]
    return subjects


def build_mimic_bp_loaders(
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
    pin_memory: bool = True,
    augment_train: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    train/val/test DataLoader 생성.

    Args:
        data_dir: datasets/mimic_bp/ 경로
        batch_size: 배치 크기
        num_workers: DataLoader workers
        pin_memory: GPU 전송 최적화
        augment_train: 학습셋 augmentation 여부

    Returns:
        train_loader, val_loader, test_loader
    """
    train_subjects = load_subject_list(os.path.join(data_dir, "train_subjects.txt"))
    val_subjects   = load_subject_list(os.path.join(data_dir, "val_subjects.txt"))
    test_subjects  = load_subject_list(os.path.join(data_dir, "test_subjects.txt"))

    print(f"  Subjects — train: {len(train_subjects)}, val: {len(val_subjects)}, test: {len(test_subjects)}")

    train_ds = MIMICBPDataset(data_dir, train_subjects, normalize=True, augment=augment_train)
    val_ds   = MIMICBPDataset(data_dir, val_subjects,   normalize=True, augment=False)
    test_ds  = MIMICBPDataset(data_dir, test_subjects,  normalize=True, augment=False)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    train_loader = DataLoader(train_ds, shuffle=True,  drop_last=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, drop_last=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, drop_last=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
