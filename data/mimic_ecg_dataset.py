"""
MIMIC-IV-ECG Streaming Dataset.

스펙:
  - 12-lead ECG, 500Hz, 5000 samples (10초)  ← PTB-XL과 동일 포맷
  - ~800K records (record_list.csv)
  - 파일 구조: files/p{group}/p{subject}/s{study}/{study_id}.dat/.hea

RAM에 전부 로드 불가 (800K × 12 × 5000 × 4B ≈ 192GB).
→ 파일 경로 리스트만 메모리에 두고, __getitem__에서 on-the-fly 로드.

Lead splitting:
  split_leads=True  → 1 record → 12 개별 (1, 5000) 샘플
  split_leads=False → 1 record → (12, 5000) 샘플

Pre-processing:
  - 500Hz, 미국 병원 데이터 → 60Hz notch
  - Baseline wander 제거 + Bandpass 0.5~40Hz (standard mode)
  - Z-normalize per sample in __getitem__
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.preprocessing import PreprocessingPipeline


class MIMICECGDataset(Dataset):
    """
    MIMIC-IV-ECG on-the-fly 스트리밍 Dataset.

    split_leads=True 기준:
      len(dataset) = n_records × 12
      __getitem__(i) → (1, 5000) float32 tensor

    split_leads=False:
      len(dataset) = n_records
      __getitem__(i) → (12, 5000) float32 tensor
    """

    def __init__(
        self,
        data_dir: str,
        record_list_csv: str = None,
        split_leads: bool = True,
        normalize: bool = True,
        max_records: Optional[int] = None,
        lead_idx: Optional[int] = None,   # 특정 lead만 사용 (None=전체)
    ):
        """
        Args:
            data_dir:        datasets/mimic-ecg/ 경로
            record_list_csv: record_list.csv 경로 (None → data_dir/record_list.csv)
            split_leads:     True → 12-lead를 개별 1-lead 샘플로 분리
            normalize:       Z-normalize per sample
            max_records:     최대 레코드 수 (None=전체, 디버깅용)
            lead_idx:        특정 lead 인덱스만 사용 (0~11, split_leads와 독립)
        """
        self.data_dir = data_dir
        self.split_leads = split_leads
        self.normalize = normalize
        self.lead_idx = lead_idx

        if record_list_csv is None:
            record_list_csv = os.path.join(data_dir, "record_list.csv")

        self.preprocessor = PreprocessingPipeline(
            sample_rate=500,
            mode="standard",     # 0.5~40Hz bandpass
            notch_freq=60.0,     # MIMIC: 미국 병원 → 60Hz
            normalize=False,     # normalize는 __getitem__에서
        )

        self.records = self._load_record_list(record_list_csv, max_records)
        print(f"  [MIMICECGDataset] {len(self.records)} records loaded "
              f"({'split leads → ' + str(len(self)) + ' samples' if split_leads else 'multi-lead'})")

    def _load_record_list(self, csv_path: str, max_records: Optional[int]) -> List[str]:
        """record_list.csv의 'path' 컬럼 → 절대 파일 경로 리스트."""
        df = pd.read_csv(csv_path)
        paths = df["path"].tolist()
        if max_records is not None:
            # 셔플 후 샘플링 (편향 없이)
            rng = np.random.default_rng(42)
            idx = rng.permutation(len(paths))[:max_records]
            paths = [paths[i] for i in idx]
        return paths

    def __len__(self) -> int:
        if self.split_leads:
            n_leads = 1 if self.lead_idx is not None else 12
            return len(self.records) * n_leads
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        if self.split_leads and self.lead_idx is None:
            record_idx = idx // 12
            lead = idx % 12
        elif self.split_leads and self.lead_idx is not None:
            record_idx = idx
            lead = self.lead_idx
        else:
            record_idx = idx
            lead = None

        signal = self._load_signal(record_idx, lead)
        return {"signal": torch.from_numpy(signal)}

    def _load_signal(self, record_idx: int, lead: Optional[int]) -> np.ndarray:
        """
        단일 레코드 로드 + 전처리.
        실패 시 zeros 반환 (학습 중단 방지).
        """
        import wfdb
        rel_path = self.records[record_idx]
        abs_path = os.path.join(self.data_dir, rel_path)

        try:
            record = wfdb.rdrecord(abs_path)
            signal = record.p_signal.T.astype(np.float32)  # (12, 5000)
        except Exception:
            # 손상된 파일: zeros 반환
            n_ch = 1 if lead is not None else 12
            return np.zeros((n_ch, 5000), dtype=np.float32)

        # 전처리 (레코드 전체에 적용)
        try:
            signal = self.preprocessor(signal).astype(np.float32)
        except Exception:
            pass  # 전처리 실패 시 raw 신호 사용

        # NaN/Inf 대체
        if not np.isfinite(signal).all():
            signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

        # Lead 선택
        if lead is not None:
            signal = signal[lead:lead+1, :]   # (1, 5000)
        # else: (12, 5000)

        # Z-normalize per sample
        if self.normalize:
            signal = _znorm(signal)

        return signal


def _znorm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean()
    std = x.std()
    return (x - mean) / (std + eps)


# ══════════════════════════════════════════════════════════════
#  Cached MIMIC Dataset (numpy, 빠른 로딩)
# ══════════════════════════════════════════════════════════════

class MIMICECGCachedDataset(Dataset):
    """
    cache_mimic.py로 생성한 numpy 캐시 파일을 사용하는 Dataset.
    wfdb / scipy 없이 np.load만으로 즉시 로드.

    split_leads=True:  (N*12, 1, 5000)  샘플 단위
    split_leads=False: (N, 12, 5000)    레코드 단위
    """

    def __init__(self, cache_path: str, split_leads: bool = True, normalize: bool = True):
        """
        Args:
            cache_path: cache_mimic.py 로 생성한 .npy 파일 경로
            split_leads: True → 12-lead 를 개별 샘플로 분리
            normalize:   Z-normalize per sample
        """
        self.split_leads = split_leads
        self.normalize = normalize

        print(f"  [MIMICECGCachedDataset] 캐시 로딩: {cache_path}")
        # mmap_mode='r' → 실제 사용 시 필요한 페이지만 OS가 메모리에 로드
        self.data = np.load(cache_path, mmap_mode='r')  # (N, 12, 5000)
        self.n_records = self.data.shape[0]
        n_samples = self.n_records * 12 if split_leads else self.n_records
        print(f"  [MIMICECGCachedDataset] {self.n_records:,} records → {n_samples:,} samples")

    def __len__(self) -> int:
        return self.n_records * 12 if self.split_leads else self.n_records

    def __getitem__(self, idx: int) -> dict:
        if self.split_leads:
            rec_idx = idx // 12
            lead    = idx  % 12
            signal  = self.data[rec_idx, lead:lead+1, :].copy().astype(np.float32)  # (1, 5000)
        else:
            signal  = self.data[idx].copy().astype(np.float32)  # (12, 5000)

        if self.normalize:
            signal = _znorm(signal)

        return {"signal": torch.from_numpy(signal)}


# ══════════════════════════════════════════════════════════════
#  Combined Pre-training Dataset
# ══════════════════════════════════════════════════════════════

class CombinedPretrainDataset(Dataset):
    """
    PTB-XL + MIT-BIH (numpy array) + MIMIC-IV-ECG (streaming) 통합 Dataset.

    PTB-XL/MIT-BIH는 이미 numpy array로 로드된 상태.
    MIMIC-IV-ECG는 MIMICECGDataset으로 스트리밍.

    전체 인덱스:
      [0 .. N_array-1]       → numpy array samples (PTB-XL, MIT-BIH)
      [N_array .. N_total-1] → MIMIC streaming samples
    """

    def __init__(
        self,
        array_signals: Optional[np.ndarray] = None,   # (N, 1, 5000)
        mimic_dataset: Optional[MIMICECGDataset] = None,
    ):
        self.array_signals = array_signals
        self.mimic_dataset = mimic_dataset

        self.n_array  = len(array_signals)  if array_signals  is not None else 0
        self.n_mimic  = len(mimic_dataset)  if mimic_dataset  is not None else 0
        self.n_total  = self.n_array + self.n_mimic

        print(f"  [CombinedPretrainDataset] "
              f"PTB-XL/MIT-BIH: {self.n_array:,}  |  "
              f"MIMIC-IV-ECG: {self.n_mimic:,}  |  "
              f"Total: {self.n_total:,}")

    def __len__(self) -> int:
        return self.n_total

    def __getitem__(self, idx: int) -> dict:
        if idx < self.n_array:
            sig = self.array_signals[idx].copy()
            sig = torch.from_numpy(sig).float()
        else:
            mimic_idx = idx - self.n_array
            item = self.mimic_dataset[mimic_idx]
            sig = item["signal"].float()
        return {"signal": sig}


def build_mimic_ecg_loader(
    data_dir: str,
    batch_size: int = 256,
    num_workers: int = 8,
    max_records: Optional[int] = None,
    split_leads: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    """MIMIC-IV-ECG pre-training DataLoader (단독 사용 시)."""
    dataset = MIMICECGDataset(
        data_dir=data_dir,
        split_leads=split_leads,
        normalize=True,
        max_records=max_records,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
