"""
Real Dataset Loaders for MIT-BIH Arrhythmia Database & PTB-XL.

MIT-BIH Arrhythmia Database:
  - 48 half-hour 2-channel ECG recordings (360Hz)
  - Beat-level annotations (N, L, R, V, A, /, f, F, j, etc.)
  - Download: https://physionet.org/content/mitdb/1.0.0/

PTB-XL:
  - 21,837 clinical 12-lead ECGs (10 sec, 500Hz or 100Hz)
  - 5 diagnostic superclasses: NORM, MI, STTC, CD, HYP
  - Download: https://physionet.org/content/ptb-xl/1.0.3/

Prerequisites:
  pip install wfdb pandas numpy scipy
"""
import os
import glob
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List
from scipy.signal import resample

from data.preprocessing import PreprocessingPipeline


# ═══════════════════════════════════════════════════════════════
#  MIT-BIH Arrhythmia Database Loader
# ═══════════════════════════════════════════════════════════════

class MITBIHLoader:
    """
    MIT-BIH Arrhythmia Database loader.

    다운로드 후 디렉토리 구조:
      mitdb/
        100.dat, 100.hea, 100.atr
        101.dat, 101.hea, 101.atr
        ...

    Beat labels mapping (AAMI 기준 5-class):
      N (Normal):         N, L, R, e, j
      S (Supraventricular): A, a, J, S
      V (Ventricular):    V, E
      F (Fusion):         F
      Q (Unknown):        /, f, Q

    두 가지 모드:
      - "beat": R-peak 중심 개별 beat segmentation (고정 윈도우)
      - "segment": 고정 길이 세그먼트 (Foundation Model pre-training용)
    """

    # AAMI 5-class mapping
    AAMI_MAPPING = {
        'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,  # Normal
        'A': 1, 'a': 1, 'J': 1, 'S': 1,            # Supraventricular
        'V': 2, 'E': 2,                              # Ventricular
        'F': 3,                                       # Fusion
        '/': 4, 'f': 4, 'Q': 4,                      # Unknown/Paced
    }

    AAMI_NAMES = ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"]

    # 표준 DS1/DS2 split (AAMI EC57 기준)
    # DS1 = train, DS2 = test → pretraining에서 DS2 제외
    DS2_TEST_RECORDS = {
        '100', '103', '105', '111', '113', '117', '121', '123',
        '200', '202', '210', '212', '213', '214', '219', '221',
        '222', '231', '232', '233', '234'
    }
    DS1_TRAIN_RECORDS = {
        '101', '106', '108', '109', '112', '114', '115', '116',
        '118', '119', '122', '124', '201', '203', '205', '207',
        '208', '209', '215', '220', '223', '228'
    }

    def __init__(self, data_dir: str, sample_rate: int = 360):
        """
        Args:
            data_dir: Path to mitdb/ directory containing .dat/.hea/.atr files
            sample_rate: Original sample rate (360Hz for MIT-BIH)
        """
        self.data_dir = data_dir
        self.sample_rate = sample_rate

        # MIT-BIH는 오래된 데이터라 노이즈가 많으므로 standard mode 사용
        self.preprocessor = PreprocessingPipeline(
            sample_rate=sample_rate,
            mode="standard",       # 0.5~40Hz bandpass, median baseline 제거
            notch_freq=60.0,       # MIT-BIH는 미국 데이터 → 60Hz
            normalize=False,       # normalization은 나중에 Dataset에서
        )
        print(f"  {self.preprocessor.describe()}")
        self._validate_dir()

    def _validate_dir(self):
        """Check if directory exists and has expected files."""
        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(
                f"MIT-BIH directory not found: {self.data_dir}\n"
                f"Download from: https://physionet.org/content/mitdb/1.0.0/\n"
                f"  wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/"
            )
        # Find record files
        hea_files = glob.glob(os.path.join(self.data_dir, "*.hea"))
        if len(hea_files) == 0:
            raise FileNotFoundError(
                f"No .hea files found in {self.data_dir}. "
                f"Ensure MIT-BIH files (.dat, .hea, .atr) are in this directory."
            )
        self.record_ids = sorted([
            os.path.splitext(os.path.basename(f))[0] for f in hea_files
        ])
        print(f"  Found {len(self.record_ids)} MIT-BIH records: {self.record_ids[:5]}...")

    def get_record_ids(self) -> List[str]:
        return self.record_ids

    def load_record(self, record_id: str) -> Tuple[np.ndarray, list, list]:
        """
        Load a single MIT-BIH record with preprocessing.

        전처리 순서:
          1. wfdb로 원시 신호 로드
          2. NaN/Flat 수정 → Clipping → Baseline 제거 → Notch → Bandpass
          (레코드 전체에 필터링 후 beat를 자르는 것이 올바른 순서.
           beat를 먼저 자르면 필터 edge effect가 생김)

        Returns:
            signal: (2, N) preprocessed 2-channel ECG
            ann_samples: list of R-peak sample indices
            ann_symbols: list of beat annotation symbols
        """
        import wfdb
        record_path = os.path.join(self.data_dir, record_id)
        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, 'atr')

        signal = record.p_signal.T  # (2, N)
        ann_samples = annotation.sample.tolist()
        ann_symbols = annotation.symbol

        # ── 전처리 (레코드 단위, beat 자르기 전) ──
        signal = self.preprocessor(signal)

        return signal, ann_samples, ann_symbols

    def load_beats(
        self,
        window_size: int = 360,      # 1 second @ 360Hz
        target_length: int = 360,     # output length per beat
        leads: str = "both",          # "both", "lead1", "lead2"
        exclude_classes: List[int] = None,  # AAMI classes to exclude
        max_per_class: int = None,    # limit per class for balancing
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        R-peak 중심으로 개별 beat를 잘라서 반환.

        Args:
            window_size: R-peak 전후 포함할 샘플 수 (좌우 window_size//2)
            target_length: 출력 beat 길이 (리샘플링)
            leads: 사용할 리드
            exclude_classes: 제외할 AAMI 클래스 번호
            max_per_class: 클래스별 최대 샘플 수

        Returns:
            beats: (N, 1, target_length) or (N, 2, target_length)
            labels: (N,) AAMI 5-class labels
        """
        # ── 캐시 우선 확인 ──
        cache_dir = os.path.join(os.path.dirname(self.data_dir), "cache")
        beat_cache = os.path.join(cache_dir, "mitbih_beats.npy")
        lbl_cache  = os.path.join(cache_dir, "mitbih_beat_labels.npy")
        if os.path.exists(beat_cache) and os.path.exists(lbl_cache):
            beats  = np.load(beat_cache)
            labels = np.load(lbl_cache)
            print(f"  [MIT-BIH] beats 캐시 로딩: {beats.shape}")
            if exclude_classes:
                mask = np.isin(labels, exclude_classes, invert=True)
                beats, labels = beats[mask], labels[mask]
            if max_per_class is not None:
                idxs = []
                for c in np.unique(labels):
                    c_idx = np.where(labels == c)[0]
                    if len(c_idx) > max_per_class:
                        c_idx = np.random.choice(c_idx, max_per_class, replace=False)
                    idxs.append(c_idx)
                idx = np.concatenate(idxs)
                beats, labels = beats[idx], labels[idx]
            return beats, labels

        import wfdb
        if exclude_classes is None:
            exclude_classes = []

        all_beats = []
        all_labels = []

        for rid in self.record_ids:
            try:
                signal, ann_samples, ann_symbols = self.load_record(rid)
            except Exception as e:
                print(f"  Warning: skipping record {rid}: {e}")
                continue

            n_samples = signal.shape[1]
            half_win = window_size // 2

            for idx, sym in zip(ann_samples, ann_symbols):
                if sym not in self.AAMI_MAPPING:
                    continue
                label = self.AAMI_MAPPING[sym]
                if label in exclude_classes:
                    continue

                # Extract window around R-peak
                start = idx - half_win
                end = idx + half_win
                if start < 0 or end > n_samples:
                    continue

                beat = signal[:, start:end]  # (2, window_size)

                # Select leads
                if leads == "lead1":
                    beat = beat[0:1, :]
                elif leads == "lead2":
                    beat = beat[1:2, :]

                # Resample to target length if needed
                if beat.shape[1] != target_length:
                    beat = resample(beat, target_length, axis=1)

                all_beats.append(beat)
                all_labels.append(label)

        beats = np.array(all_beats, dtype=np.float32)
        labels = np.array(all_labels, dtype=np.int64)

        # Class balancing (optional)
        if max_per_class is not None:
            balanced_idx = []
            for c in range(5):
                class_idx = np.where(labels == c)[0]
                if len(class_idx) > max_per_class:
                    class_idx = np.random.choice(class_idx, max_per_class, replace=False)
                balanced_idx.extend(class_idx)
            balanced_idx = np.array(balanced_idx)
            np.random.shuffle(balanced_idx)
            beats = beats[balanced_idx]
            labels = labels[balanced_idx]

        print(f"  MIT-BIH beats loaded: {beats.shape}")
        for c in range(5):
            count = (labels == c).sum()
            print(f"    {self.AAMI_NAMES[c]}: {count}")

        return beats, labels

    def load_segments(
        self,
        segment_length: int = 5000,   # 고정 길이 세그먼트 (5000 samples)
        target_rate: int = 500,        # 목표 샘플레이트
        leads: str = "lead1",
        exclude_test: bool = True,     # DS2 test records pretraining에서 제외
    ) -> np.ndarray:
        """
        라벨 없이 고정 길이 세그먼트로 자르기 (Pre-training용).

        Args:
            segment_length: 목표 세그먼트 길이 (target_rate 기준)
            target_rate: 목표 샘플레이트
            leads: 사용할 리드

        Returns:
            segments: (N, 1or2, segment_length)
        """
        # DS2 test records 제외 (data leakage 방지)
        record_ids = self.record_ids
        if exclude_test:
            record_ids = [r for r in record_ids if r not in self.DS2_TEST_RECORDS]
            excluded = len(self.record_ids) - len(record_ids)
            print(f"  [MIT-BIH] pretrain records: {len(record_ids)} "
                  f"(DS2 test {excluded}개 제외)")

        # ── 캐시 우선 확인 ──
        cache_dir = os.path.join(os.path.dirname(self.data_dir), "cache")
        cache_path = os.path.join(cache_dir, "mitbih_segments.npy")
        if os.path.exists(cache_path) and not exclude_test:
            segs = np.load(cache_path)
            print(f"  [MIT-BIH] segments 캐시 로딩: {segs.shape}")
            return segs

        import wfdb
        # 원본 sample rate 기준 세그먼트 길이
        orig_seg_len = int(segment_length * self.sample_rate / target_rate)
        segments = []

        for rid in record_ids:
            try:
                signal, _, _ = self.load_record(rid)
            except Exception as e:
                print(f"  Warning: skipping {rid}: {e}")
                continue

            if leads == "lead1":
                signal = signal[0:1, :]
            elif leads == "lead2":
                signal = signal[1:2, :]

            n_samples = signal.shape[1]

            # Sliding window (50% overlap)
            stride = orig_seg_len // 2
            for start in range(0, n_samples - orig_seg_len, stride):
                seg = signal[:, start:start + orig_seg_len]

                # Resample to target rate
                if target_rate != self.sample_rate:
                    seg = resample(seg, segment_length, axis=1)

                segments.append(seg)

        segments = np.array(segments, dtype=np.float32)
        print(f"  MIT-BIH segments for pre-training: {segments.shape}")
        return segments

    def load_segments_with_labels(
        self,
        segment_length: int = 5000,
        target_rate: int = 500,
        leads: str = "lead1",
        exclude_classes: List[int] = None,
        label_strategy: str = "ratio_threshold",
        abnormal_min_ratio: float = 0.15,
        abnormal_overlap_ratio: float = 0.5,
        max_per_class: int = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        라벨 있는 세그먼트 로드 (Fine-tuning용).

        2-pass 전략으로 비정상 클래스 데이터를 보강:
          Pass 1: non-overlapping 세그먼트 → Normal + 비정상 모두 수집
          Pass 2: 비정상 beat가 있는 구간만 50% overlap으로 추가 수집
                  (비정상 데이터가 부족한 MIT-BIH 특성상 필요)

        Args:
            segment_length: 목표 세그먼트 길이 (target_rate 기준)
            target_rate: 목표 샘플레이트
            leads: 사용할 리드
            exclude_classes: 제외할 AAMI 클래스 번호
            label_strategy: 라벨 결정 전략
            abnormal_min_ratio: 비정상 beat 최소 비율 (0~1)
            abnormal_overlap_ratio: 비정상 구간 overlap 비율
            max_per_class: 클래스별 최대 샘플 수
        """
        import wfdb
        from collections import Counter

        if exclude_classes is None:
            exclude_classes = []

        abnormal_priority = {2: 4, 1: 3, 3: 2, 4: 1, 0: 0}
        orig_seg_len = int(segment_length * self.sample_rate / target_rate)

        all_segments = []
        all_labels = []
        skipped_noisy = 0

        for rid in self.record_ids:
            try:
                signal, ann_samples, ann_symbols = self.load_record(rid)
            except Exception as e:
                print(f"  Warning: skipping {rid}: {e}")
                continue

            if leads == "lead1":
                signal = signal[0:1, :]
            elif leads == "lead2":
                signal = signal[1:2, :]

            n_samples = signal.shape[1]

            # ── 비정상 beat 위치 사전 수집 ──
            abnormal_positions = []
            for ann_idx, ann_sym in zip(ann_samples, ann_symbols):
                if ann_sym in self.AAMI_MAPPING:
                    c = self.AAMI_MAPPING[ann_sym]
                    if c != 0 and c not in exclude_classes:
                        abnormal_positions.append(ann_idx)

            # ── Pass 1: Non-overlapping 세그먼트 ──
            stride_normal = orig_seg_len
            for start in range(0, n_samples - orig_seg_len, stride_normal):
                label = self._label_segment(
                    start, start + orig_seg_len, ann_samples, ann_symbols,
                    exclude_classes, label_strategy, abnormal_min_ratio,
                    abnormal_priority,
                )
                if label is None:
                    skipped_noisy += 1
                    continue
                if label == -1:  # no beats
                    continue

                seg = signal[:, start:start + orig_seg_len]
                if target_rate != self.sample_rate:
                    seg = resample(seg, segment_length, axis=1)
                all_segments.append(seg)
                all_labels.append(label)

            # ── Pass 2: 비정상 beat 주변 overlap 세그먼트 추가 ──
            stride_abnormal = int(orig_seg_len * (1 - abnormal_overlap_ratio))
            visited_starts = set()

            for abn_pos in abnormal_positions:
                # 비정상 beat를 포함하는 여러 윈도우 생성
                for offset in range(-orig_seg_len + stride_abnormal, stride_abnormal, stride_abnormal):
                    start = abn_pos + offset
                    start = max(0, start)
                    end = start + orig_seg_len

                    if end > n_samples:
                        continue

                    # Pass 1과 중복 방지 (근사적)
                    grid_key = start // stride_abnormal
                    if grid_key in visited_starts:
                        continue
                    visited_starts.add(grid_key)

                    label = self._label_segment(
                        start, end, ann_samples, ann_symbols,
                        exclude_classes, label_strategy, abnormal_min_ratio,
                        abnormal_priority,
                    )
                    if label is None or label == -1 or label == 0:
                        continue  # Pass 2는 비정상만 추가

                    seg = signal[:, start:end]
                    if target_rate != self.sample_rate:
                        seg = resample(seg, segment_length, axis=1)
                    all_segments.append(seg)
                    all_labels.append(label)

        if skipped_noisy > 0:
            print(f"  Skipped {skipped_noisy} noisy segments (abnormal ratio < {abnormal_min_ratio})")

        segments = np.array(all_segments, dtype=np.float32)
        labels = np.array(all_labels, dtype=np.int64)

        # 클래스 밸런싱
        if max_per_class is not None:
            unique_classes = np.unique(labels)
            balanced_idx = []
            for c in unique_classes:
                class_idx = np.where(labels == c)[0]
                if len(class_idx) > max_per_class:
                    class_idx = np.random.choice(class_idx, max_per_class, replace=False)
                balanced_idx.extend(class_idx)
            balanced_idx = np.array(balanced_idx)
            np.random.shuffle(balanced_idx)
            segments = segments[balanced_idx]
            labels = labels[balanced_idx]

        print(f"  MIT-BIH labeled segments: {segments.shape}")
        print(f"  Label strategy: {label_strategy}, min_ratio: {abnormal_min_ratio}")
        unique_labels = np.unique(labels)
        for c in unique_labels:
            name = self.AAMI_NAMES[c] if c < len(self.AAMI_NAMES) else f"Class{c}"
            print(f"    {name}: {(labels == c).sum()}")

        return segments, labels

    def _label_segment(
        self,
        start: int, end: int,
        ann_samples: list, ann_symbols: list,
        exclude_classes: list,
        label_strategy: str,
        abnormal_min_ratio: float,
        abnormal_priority: dict,
    ) -> Optional[int]:
        """
        세그먼트 라벨 결정 헬퍼.
        Returns: label (int), None (skip noisy), -1 (no beats)
        """
        from collections import Counter

        beat_classes = []
        for ann_idx, ann_sym in zip(ann_samples, ann_symbols):
            if start <= ann_idx < end and ann_sym in self.AAMI_MAPPING:
                beat_classes.append(self.AAMI_MAPPING[ann_sym])

        if len(beat_classes) == 0:
            return -1

        beat_classes_filtered = [c for c in beat_classes if c not in exclude_classes]
        if len(beat_classes_filtered) == 0:
            return -1

        n_total = len(beat_classes_filtered)
        counter = Counter(beat_classes_filtered)

        if label_strategy == "ratio_threshold":
            abnormal_classes = {c: cnt for c, cnt in counter.items() if c != 0}
            if not abnormal_classes:
                return 0  # Normal
            top_abnormal = max(
                abnormal_classes.items(),
                key=lambda x: (x[1], abnormal_priority.get(x[0], 0))
            )
            ratio = top_abnormal[1] / n_total
            if ratio >= abnormal_min_ratio:
                return top_abnormal[0]
            else:
                return None  # noisy

        elif label_strategy == "majority":
            return counter.most_common(1)[0][0]

        elif label_strategy == "pure_only":
            unique = set(beat_classes_filtered)
            if len(unique) != 1:
                return None
            return unique.pop()

        elif label_strategy == "any_abnormal":
            return max(beat_classes_filtered, key=lambda c: abnormal_priority.get(c, 0))

        return None


# ═══════════════════════════════════════════════════════════════
#  PTB-XL Database Loader
# ═══════════════════════════════════════════════════════════════

class PTBXLLoader:
    """
    PTB-XL ECG Database loader.

    다운로드 후 디렉토리 구조:
      ptb-xl/
        ptbxl_database.csv
        scp_statements.csv
        records100/
          00000/
            00001_lr.dat, 00001_lr.hea
            ...
        records500/
          00000/
            00001_hr.dat, 00001_hr.hea
            ...

    5 Diagnostic Superclasses:
      NORM - Normal ECG
      MI   - Myocardial Infarction
      STTC - ST/T Change
      CD   - Conduction Disturbance
      HYP  - Hypertrophy
    """

    SUPERCLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
    SUPERCLASS_TO_IDX = {name: i for i, name in enumerate(SUPERCLASS_NAMES)}

    def __init__(self, data_dir: str, sampling_rate: int = 500):
        """
        Args:
            data_dir: Path to ptb-xl/ root directory
            sampling_rate: 100 or 500 Hz
        """
        self.data_dir = data_dir
        self.sampling_rate = sampling_rate

        # PTB-XL은 상대적으로 깨끗 → diagnostic mode (0.05~150Hz)
        self.preprocessor = PreprocessingPipeline(
            sample_rate=sampling_rate,
            mode="diagnostic",     # 0.05~150Hz bandpass, 고주파 진단정보 보존
            notch_freq=50.0,       # PTB-XL은 유럽 데이터 → 50Hz
            normalize=False,       # normalization은 나중에 Dataset에서
        )
        print(f"  {self.preprocessor.describe()}")
        self._validate_and_load_metadata()

    def _validate_and_load_metadata(self):
        """Load and parse PTB-XL metadata CSV."""
        csv_path = os.path.join(self.data_dir, "ptbxl_database.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"ptbxl_database.csv not found in {self.data_dir}\n"
                f"Download from: https://physionet.org/content/ptb-xl/1.0.3/\n"
                f"  wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/"
            )

        self.metadata = pd.read_csv(csv_path, index_col='ecg_id')

        # Parse SCP codes from string to dict
        import ast
        self.metadata['scp_codes'] = self.metadata['scp_codes'].apply(
            lambda x: ast.literal_eval(x)
        )

        # Load SCP statements for mapping to superclasses
        scp_path = os.path.join(self.data_dir, "scp_statements.csv")
        self.scp_df = pd.read_csv(scp_path, index_col=0)
        self.scp_df = self.scp_df[self.scp_df.diagnostic == 1]

        # Determine record path prefix
        if self.sampling_rate == 500:
            self.path_col = 'filename_hr'
        else:
            self.path_col = 'filename_lr'

        print(f"  PTB-XL metadata loaded: {len(self.metadata)} records")
        print(f"  Sampling rate: {self.sampling_rate}Hz")
        print(f"  SCP diagnostic codes: {len(self.scp_df)}")

    def _get_superclass_label(self, scp_codes: dict) -> Optional[int]:
        """
        SCP codes → single superclass label.
        가장 높은 likelihood를 가진 diagnostic superclass를 반환.
        Multi-label인 경우 가장 확률 높은 것 선택.
        """
        superclass_scores = {sc: 0.0 for sc in self.SUPERCLASS_NAMES}

        for code, likelihood in scp_codes.items():
            if code in self.scp_df.index:
                superclass = self.scp_df.loc[code, 'diagnostic_class']
                if superclass in superclass_scores:
                    superclass_scores[superclass] += likelihood

        # 최고 점수 superclass
        best_class = max(superclass_scores, key=superclass_scores.get)
        if superclass_scores[best_class] == 0:
            return None  # 유효한 진단 없음

        return self.SUPERCLASS_TO_IDX[best_class]

    def _get_multilabel(self, scp_codes: dict, threshold: float = 50.0) -> np.ndarray:
        """
        SCP codes → multi-label binary vector (5-dim).
        likelihood가 threshold 이상인 모든 superclass를 1로 설정.
        """
        label = np.zeros(len(self.SUPERCLASS_NAMES), dtype=np.float32)

        for code, likelihood in scp_codes.items():
            if code in self.scp_df.index and likelihood >= threshold:
                superclass = self.scp_df.loc[code, 'diagnostic_class']
                if superclass in self.SUPERCLASS_TO_IDX:
                    label[self.SUPERCLASS_TO_IDX[superclass]] = 1.0

        return label

    def load_record(self, row) -> Optional[np.ndarray]:
        """
        Load a single ECG record with preprocessing.
        Quality check 결과와 무관하게 전처리된 신호를 반환.
        (12-lead 중 일부 lead만 노이즈가 있어도 전체가 reject되는 문제 방지)
        """
        import wfdb
        filepath = os.path.join(self.data_dir, row[self.path_col])
        try:
            record = wfdb.rdrecord(filepath)
            signal = record.p_signal.T  # (12, L)
            signal = signal.astype(np.float32)

            # 전처리 적용 (quality check하되 reject는 안 함)
            signal = self.preprocessor(signal, return_quality=False)
            return signal
        except Exception as e:
            return None

    def load_dataset(
        self,
        label_mode: str = "single",         # "single" or "multi"
        n_leads: Optional[int] = None,       # None=12, 1=lead I only
        target_length: Optional[int] = None, # resample to this length
        strat_fold: Optional[int] = None,    # specific fold (1-10)
        split: str = "all",                  # "train", "val", "test", "all"
        max_samples: Optional[int] = None,   # limit for debugging
        exclude_no_label: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        전체 PTB-XL 데이터셋 로드.

        PTB-XL은 자체 10-fold 분할이 있음:
          - Train: fold 1-8
          - Val:   fold 9
          - Test:  fold 10

        Args:
            label_mode: "single" (5-class) or "multi" (multi-label)
            n_leads: 사용할 리드 수 (None=12-lead 전체)
            target_length: 리샘플링 목표 길이 (None=원본 유지)
            strat_fold: 특정 fold만 로드
            split: "train"(fold 1-8), "val"(fold 9), "test"(fold 10), "all"
            max_samples: 디버깅용 최대 샘플 수
            exclude_no_label: 라벨 없는 레코드 제외

        Returns:
            signals: (N, C, L) ECG signals
            labels: (N,) for single, (N, 5) for multi
            folds: (N,) fold assignments
        """
        # Filter metadata
        df = self.metadata.copy()
        if split == "train":
            df = df[df.strat_fold.isin(range(1, 9))]
        elif split == "val":
            df = df[df.strat_fold == 9]
        elif split == "test":
            df = df[df.strat_fold == 10]
        elif strat_fold is not None:
            df = df[df.strat_fold == strat_fold]
        if max_samples is not None:
            df = df.head(max_samples)

        # ── 캐시 우선 확인 ──
        cache_dir = os.path.join(os.path.dirname(self.data_dir), "cache")
        sig_cache = os.path.join(cache_dir, "ptbxl_signals.npy")
        lbl_cache = os.path.join(cache_dir, "ptbxl_labels.npy")
        fld_cache = os.path.join(cache_dir, "ptbxl_folds.npy")

        if os.path.exists(sig_cache) and os.path.exists(lbl_cache):
            print(f"  [PTB-XL] 캐시 로딩 ({split})...")
            all_signals = np.load(sig_cache, mmap_mode='r')  # (N, 12, 5000)
            all_labels  = np.load(lbl_cache)
            all_folds   = np.load(fld_cache) if os.path.exists(fld_cache) else np.zeros(len(all_signals))

            # fold 기반 split 적용
            if split == "train":
                mask = all_folds <= 8
            elif split == "val":
                mask = all_folds == 9
            elif split == "test":
                mask = all_folds == 10
            else:
                mask = np.ones(len(all_signals), dtype=bool)

            signals = all_signals[mask].copy().astype(np.float32)
            labels  = all_labels[mask]
            folds   = all_folds[mask]

            if exclude_no_label:
                valid = labels != -1 if labels.ndim == 1 else labels.sum(axis=1) > 0
                signals, labels, folds = signals[valid], labels[valid], folds[valid]

            if n_leads == 1:
                signals = signals[:, 0:1, :]
            elif n_leads is not None and n_leads < 12:
                signals = signals[:, :n_leads, :]

            if target_length is not None and signals.shape[2] != target_length:
                signals = resample(signals, target_length, axis=2)

            print(f"  PTB-XL loaded (cache): {signals.shape}")
            return signals, labels, folds.astype(np.int64)

        # ── 캐시 없으면 wfdb 로딩 ──
        import wfdb
        signals_list = []
        labels_list = []
        folds_list = []
        skipped = 0

        print(f"  Loading {len(df)} PTB-XL records ({split})...")

        for idx, (ecg_id, row) in enumerate(df.iterrows()):
            if label_mode == "single":
                label = self._get_superclass_label(row['scp_codes'])
                if label is None and exclude_no_label:
                    skipped += 1
                    continue
                if label is None:
                    label = 0
            else:
                label = self._get_multilabel(row['scp_codes'])
                if label.sum() == 0 and exclude_no_label:
                    skipped += 1
                    continue

            signal = self.load_record(row)
            if signal is None:
                skipped += 1
                continue

            if n_leads == 1:
                signal = signal[0:1, :]
            elif n_leads is not None and n_leads < 12:
                signal = signal[:n_leads, :]

            if target_length is not None and signal.shape[1] != target_length:
                signal = resample(signal, target_length, axis=1)

            signals_list.append(signal)
            labels_list.append(label)
            folds_list.append(row['strat_fold'])

            if (idx + 1) % 2000 == 0:
                print(f"    Loaded {idx + 1}/{len(df)} records...")

        signals = np.array(signals_list, dtype=np.float32)
        labels  = np.array(labels_list)
        folds   = np.array(folds_list, dtype=np.int64)

        print(f"  PTB-XL loaded: {signals.shape}, skipped: {skipped}")
        if label_mode == "single":
            for c, name in enumerate(self.SUPERCLASS_NAMES):
                print(f"    {name}: {(labels == c).sum()}")

        return signals, labels, folds

    def load_segments_for_pretraining(
        self,
        target_length: int = 5000,
        max_samples: Optional[int] = None,
        split_leads: bool = True,
        pretrain_folds: tuple = (1, 2, 3, 4, 5, 6, 7, 8),  # fold 9=val, 10=test 제외
    ) -> np.ndarray:
        """
        라벨 없이 pre-training용 세그먼트 로드.

        Data leakage 방지: fold 9(val), fold 10(test)는 pretraining에서 제외.
        finetuning/evaluation에서 fold 10을 test로 사용하므로
        pretrain 시 해당 레코드를 보지 않아야 함.

        split_leads=True이면 12-lead를 개별 1-lead 샘플로 분리:
          1개 레코드 (12, 5000) → 12개 샘플 (1, 5000)

        Returns:
            segments: (N, 1, L)
        """
        # fold 1~8만 사용 (test fold 10 제외)
        df_all = self.metadata
        df = df_all[df_all['strat_fold'].isin(pretrain_folds)]
        n_excluded = len(df_all) - len(df)
        print(f"  [PTB-XL] pretrain folds {list(pretrain_folds)}: "
              f"{len(df):,} records (fold 9,10 제외: {n_excluded}개)")

        # ── 캐시 우선 확인 ──
        cache_dir = os.path.join(os.path.dirname(self.data_dir), "cache")
        cache_path = os.path.join(cache_dir, "ptbxl_signals.npy")
        fld_cache  = os.path.join(cache_dir, "ptbxl_folds.npy")
        if os.path.exists(cache_path) and os.path.exists(fld_cache):
            print(f"  [PTB-XL] 캐시 로딩 (pretrain folds only)...")
            all_records = np.load(cache_path, mmap_mode='r')  # (N, 12, 5000)
            all_folds   = np.load(fld_cache)
            mask = np.isin(all_folds, pretrain_folds)
            records = all_records[mask].copy().astype(np.float32)
            if target_length != records.shape[2]:
                records = resample(records, target_length, axis=2)
            if split_leads:
                segments = records.reshape(len(records) * 12, 1, records.shape[2])
            else:
                segments = records[:, 0:1, :]
            segments = segments.astype(np.float32)
            if max_samples and len(segments) > max_samples:
                idx = np.random.permutation(len(segments))[:max_samples]
                segments = segments[idx]
            print(f"  PTB-XL pre-training segments (cache): {segments.shape}")
            return segments

        # ── 캐시 없으면 wfdb 로딩 ──
        import wfdb
        if max_samples:
            df = df.head(max_samples)

        segments = []
        for idx, (ecg_id, row) in enumerate(df.iterrows()):
            signal = self.load_record(row)
            if signal is None:
                continue

            # signal: (12, L)
            if signal.shape[1] != target_length:
                signal = resample(signal, target_length, axis=1)

            if split_leads:
                for lead_idx in range(signal.shape[0]):
                    lead_signal = signal[lead_idx:lead_idx+1, :]  # (1, L)
                    segments.append(lead_signal)
            else:
                segments.append(signal[0:1, :])

            if (idx + 1) % 5000 == 0:
                print(f"    Processed {idx + 1}/{len(df)} records...")

        segments = np.array(segments, dtype=np.float32)
        if split_leads:
            print(f"  PTB-XL pre-training segments: {segments.shape} "
                  f"({len(df)} records × 12 leads)")
        else:
            print(f"  PTB-XL pre-training segments: {segments.shape}")
        return segments


# ═══════════════════════════════════════════════════════════════
#  Combined Dataset Builder
# ═══════════════════════════════════════════════════════════════

class RealDatasetBuilder:
    """
    MIT-BIH + PTB-XL + MIMIC-IV-ECG 데이터를 Foundation Model 파이프라인에 맞게 조합.

    Pre-training: 모든 데이터셋의 라벨 없는 세그먼트를 합침
    Fine-tuning:  각 데이터셋의 라벨 있는 데이터를 Task별로 사용

    Task 매핑:
      - MIT-BIH → beat-level 부정맥 분류 (AAMI 5-class)
      - PTB-XL → record-level 진단 분류 (5 superclass)

    Pre-training 스케일:
      - PTB-XL (21K×12) ≈ 252K
      - MIT-BIH           ≈ 2K
      - MIMIC-IV-ECG (800K×12) ≈ 9.6M  ← 스트리밍, RAM 불필요
    """

    def __init__(
        self,
        mitbih_dir: Optional[str] = None,
        ptbxl_dir: Optional[str] = None,
        mimic_ecg_dir: Optional[str] = None,
        target_length: int = 5000,
        target_rate: int = 500,
    ):
        self.target_length = target_length
        self.target_rate = target_rate
        self.mitbih = None
        self.ptbxl = None
        self.mimic_ecg_dir = None

        if mitbih_dir and os.path.isdir(mitbih_dir):
            print("\n[MIT-BIH Arrhythmia Database]")
            self.mitbih = MITBIHLoader(mitbih_dir)

        if ptbxl_dir and os.path.isdir(ptbxl_dir):
            print("\n[PTB-XL Database]")

        if mimic_ecg_dir and os.path.isdir(mimic_ecg_dir):
            csv_path = os.path.join(mimic_ecg_dir, "record_list.csv")
            if os.path.exists(csv_path):
                self.mimic_ecg_dir = mimic_ecg_dir
                import pandas as _pd
                n = len(_pd.read_csv(csv_path))
                print(f"\n[MIMIC-IV-ECG] {n:,} records found (streaming, 12-lead × {n:,} = {n*12:,} samples)")
            else:
                print(f"\n[MIMIC-IV-ECG] Warning: record_list.csv not found in {mimic_ecg_dir}")
            self.ptbxl = PTBXLLoader(ptbxl_dir, sampling_rate=target_rate)

        if self.mitbih is None and self.ptbxl is None:
            raise ValueError(
                "At least one dataset directory must be valid.\n"
                "Provide mitbih_dir and/or ptbxl_dir."
            )

    def build_pretraining_data(
        self,
        max_mitbih: Optional[int] = None,
        max_ptbxl: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pre-training 데이터 구축 (라벨 없음, ECG 세그먼트만).
        PTB-XL + MIT-BIH만 numpy array로 반환.
        MIMIC-IV-ECG는 build_pretraining_dataset()으로 스트리밍 Dataset 사용.

        Returns:
            signals: (N, 1, target_length)
            signal_types: (N,) all zeros
        """
        segments = []

        if self.mitbih:
            print("\n  Loading MIT-BIH segments for pre-training...")
            mitbih_segs = self.mitbih.load_segments(
                segment_length=self.target_length,
                target_rate=self.target_rate,
                leads="lead1",
            )
            if max_mitbih and len(mitbih_segs) > max_mitbih:
                idx = np.random.choice(len(mitbih_segs), max_mitbih, replace=False)
                mitbih_segs = mitbih_segs[idx]
            segments.append(mitbih_segs)

        if self.ptbxl:
            print("\n  Loading PTB-XL segments for pre-training (12-lead → individual samples)...")
            ptbxl_segs = self.ptbxl.load_segments_for_pretraining(
                target_length=self.target_length,
                max_samples=max_ptbxl,
                split_leads=True,
            )
            segments.append(ptbxl_segs)

        all_signals = np.concatenate(segments, axis=0)
        signal_types = np.zeros(len(all_signals), dtype=np.int64)

        idx = np.random.permutation(len(all_signals))
        all_signals = all_signals[idx]
        signal_types = signal_types[idx]

        print(f"\n  Total pre-training data (PTB-XL+MIT-BIH): {all_signals.shape}")
        return all_signals, signal_types

    def build_pretraining_dataset(
        self,
        max_mitbih: Optional[int] = None,
        max_ptbxl: Optional[int] = None,
        max_mimic: Optional[int] = None,
    ):
        """
        MIMIC-IV-ECG 포함 통합 pre-training Dataset 반환 (스트리밍).

        PTB-XL/MIT-BIH는 numpy array로 메모리 로드.
        MIMIC-IV-ECG는 CombinedPretrainDataset을 통해 on-the-fly 로드.

        Returns:
            CombinedPretrainDataset (torch Dataset)
        """
        from data.mimic_ecg_dataset import (
            CombinedPretrainDataset, MIMICECGDataset, MIMICECGCachedDataset
        )

        # PTB-XL + MIT-BIH (numpy)
        if self.mitbih or self.ptbxl:
            array_signals, _ = self.build_pretraining_data(max_mitbih, max_ptbxl)
        else:
            array_signals = None

        # MIMIC-IV-ECG: 캐시 있으면 빠른 Dataset, 없으면 streaming
        mimic_dataset = None
        if self.mimic_ecg_dir:
            n = max_mimic or 30000
            cache_path = os.path.join(
                self.mimic_ecg_dir + "-cache", f"mimic_{n}rec.npy"
            )
            if os.path.exists(cache_path):
                print(f"\n  [MIMIC] 캐시 발견 → 빠른 로딩 사용: {cache_path}")
                mimic_dataset = MIMICECGCachedDataset(
                    cache_path=cache_path,
                    split_leads=True,
                    normalize=True,
                )
            else:
                print(f"\n  [MIMIC] 캐시 없음 → on-the-fly streaming 사용")
                print(f"  (캐시 생성: python cache_mimic.py --max_records {n})")
                mimic_dataset = MIMICECGDataset(
                    data_dir=self.mimic_ecg_dir,
                    split_leads=True,
                    normalize=True,
                    max_records=max_mimic,
                )

        return CombinedPretrainDataset(
            array_signals=array_signals,
            mimic_dataset=mimic_dataset,
        )

    def build_mitbih_task(
        self,
        label_strategy: str = "ratio_threshold",
        max_per_class: int = 3000,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        MIT-BIH 부정맥 segment-level classification (3-class).
        Normal(0) / Supraventricular(1) / Ventricular(2) 만 사용.
        Fusion(3)과 Unknown(4)은 데이터가 너무 적어 제외.

        Returns:
            segments: (N, 1, target_length)
            labels: (N,) 0=Normal, 1=Supraventricular, 2=Ventricular
            class_names: ["Normal", "Supraventricular", "Ventricular"]
        """
        assert self.mitbih is not None, "MIT-BIH data directory not provided"

        # Fusion(3), Unknown(4) 제외 → N/S/V 3-class만
        exclude = [3, 4]

        segments, labels = self.mitbih.load_segments_with_labels(
            segment_length=self.target_length,
            target_rate=self.target_rate,
            leads="lead1",
            exclude_classes=exclude,
            label_strategy=label_strategy,
            abnormal_min_ratio=0.15,
            abnormal_overlap_ratio=0.5,
            max_per_class=max_per_class,
        )

        # N(0)/S(1)/V(2) → 이미 0,1,2이므로 재매핑은 실제 존재하는 클래스만
        class_names = ["Normal", "Supraventricular", "Ventricular"]

        # 라벨 확인 및 0,1,2로 재매핑 (혹시 빠진 클래스가 있을 경우 대비)
        unique_labels = sorted(np.unique(labels))
        label_map = {old: new for new, old in enumerate(unique_labels)}
        labels = np.array([label_map[l] for l in labels], dtype=np.int64)
        class_names = [self.mitbih.AAMI_NAMES[c] for c in unique_labels]

        return segments, labels, class_names

    def build_mitbih_beat_task(
        self,
        beat_length: int = 500,
        max_per_class: int = 5000,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        MIT-BIH beat-level 5-class (AAMI) 분류 — SOTA 비교용.

        R-peak 중심 ~1.4초 beat를 잘라서 500 samples (patch_size=50 → 10 patches).
        Pre-trained backbone의 가변 길이 지원으로 동일 모델에서 동작.
        기존 논문들과 동일한 task이므로 직접 성능 비교 가능.

        AAMI 5-class:
          N(0)=Normal, S(1)=Supraventricular, V(2)=Ventricular,
          F(3)=Fusion, Q(4)=Unknown

        Args:
            beat_length: 출력 beat 길이 (500 = patch_size 50의 배수 → 10 patches)
            max_per_class: 클래스별 최대 샘플 수

        Returns:
            beats: (N, 1, beat_length)
            labels: (N,) AAMI 5-class
            class_names: list of 5 class names
        """
        assert self.mitbih is not None, "MIT-BIH data directory not provided"

        # 원본 sample rate 기준 윈도우 크기
        # 360Hz에서 500 samples @ 500Hz = 360 samples @ 360Hz = 1초
        window_size = int(beat_length * self.mitbih.sample_rate / self.target_rate)

        beats, labels = self.mitbih.load_beats(
            window_size=window_size,
            target_length=beat_length,
            leads="lead1",
            exclude_classes=[],     # 5-class 전부 사용
            max_per_class=max_per_class,
        )

        class_names = self.mitbih.AAMI_NAMES  # ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"]
        return beats, labels, class_names

    def build_ptbxl_task(
        self,
        n_leads: int = 1,
        label_mode: str = "single",
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        PTB-XL 진단 분류 데이터 구축 (공식 train/val/test split).

        Returns:
            dict with "train", "val", "test" keys, each containing:
              (signals, labels)
        """
        assert self.ptbxl is not None, "PTB-XL data directory not provided"

        result = {}
        for split in ["train", "val", "test"]:
            signals, labels, folds = self.ptbxl.load_dataset(
                label_mode=label_mode,
                n_leads=n_leads,
                target_length=self.target_length,
                split=split,
            )
            result[split] = (signals, labels)

        return result

    def print_summary(self):
        """Print dataset availability and preprocessing summary."""
        print("\n" + "=" * 60)
        print("Dataset Summary")
        print("=" * 60)
        print(f"  MIT-BIH: {'Available' if self.mitbih else 'Not found'}")
        if self.mitbih:
            print(f"    Records: {len(self.mitbih.record_ids)}")
            print(f"    Sample rate: {self.mitbih.sample_rate}Hz")
            print(f"    Preprocessing: standard (0.5~40Hz, 60Hz notch, median baseline)")
        print(f"  PTB-XL:  {'Available' if self.ptbxl else 'Not found'}")
        if self.ptbxl:
            print(f"    Records: {len(self.ptbxl.metadata)}")
            print(f"    Sample rate: {self.ptbxl.sampling_rate}Hz")
            print(f"    Preprocessing: diagnostic (0.05~150Hz, 50Hz notch, median baseline)")
            print(f"    Pre-training: 12-lead split → ~{len(self.ptbxl.metadata) * 12:,} samples")
        print(f"  MIMIC-IV-ECG: {'Available (streaming)' if self.mimic_ecg_dir else 'Not found'}")
        if self.mimic_ecg_dir:
            import pandas as _pd
            n = len(_pd.read_csv(os.path.join(self.mimic_ecg_dir, "record_list.csv")))
            print(f"    Records: {n:,} (12-lead split → ~{n*12:,} samples)")
            print(f"    Sample rate: 500Hz, 5000 samples (10sec)")
            print(f"    Preprocessing: standard (0.5~40Hz, 60Hz notch) — streaming")
        print(f"  Target length: {self.target_length}")
        print(f"  Target rate: {self.target_rate}Hz")
        print()
        print("  Preprocessing Pipeline (both datasets):")
        print("    1. NaN/Inf detection + linear interpolation")
        print("    2. Flat line detection (>0.5s) + interpolation")
        print("    3. Amplitude clipping (±10σ)")
        print("    4. Baseline wander removal (2-stage median filter)")
        print("    5. Notch filter (50/60Hz + harmonics)")
        print("    6. Bandpass filter (dataset-specific cutoffs)")
        print("    7. Quality check → reject bad signals")
        print("    8. Z-normalization (per-sample, in DataLoader)")
        print("=" * 60)