"""
ECG/PPG Signal Preprocessing Pipeline.

표준 임상 ECG 전처리:
1. NaN / Flat 구간 감지 및 보간
2. Amplitude clipping (이상치 제한)
3. Baseline wander 제거 (고역통과 or median filter)
4. Powerline noise 제거 (50/60Hz notch filter)
5. Bandpass filter (0.5~40Hz or 0.05~150Hz)
6. Z-normalization (per-signal)
7. 품질 검사 (Quality check)

Usage:
    preprocessor = ECGPreprocessor(sample_rate=500)
    clean_signal = preprocessor(raw_signal)

    # 또는 파이프라인으로
    pipeline = PreprocessingPipeline(sample_rate=500, mode="standard")
    clean_signal, is_valid = pipeline(raw_signal)
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, medfilt
from scipy.interpolate import interp1d
from typing import Tuple, Optional


# ═══════════════════════════════════════════════════════════════
#  Individual Preprocessing Steps
# ═══════════════════════════════════════════════════════════════

def detect_and_fix_nan(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    NaN 및 Inf 감지 후 선형 보간으로 복구.

    Args:
        signal: (C, L) or (L,)
    Returns:
        fixed_signal, n_bad_samples
    """
    result = signal.copy()
    is_1d = result.ndim == 1

    if is_1d:
        result = result[np.newaxis, :]  # (1, L)

    n_bad = 0
    for ch in range(result.shape[0]):
        bad_mask = np.isnan(result[ch]) | np.isinf(result[ch])
        n_bad += bad_mask.sum()

        if bad_mask.any():
            good_idx = np.where(~bad_mask)[0]
            bad_idx = np.where(bad_mask)[0]

            if len(good_idx) >= 2:
                interp_fn = interp1d(
                    good_idx, result[ch, good_idx],
                    kind="linear", fill_value="extrapolate",
                )
                result[ch, bad_idx] = interp_fn(bad_idx)
            else:
                # 유효 데이터가 거의 없으면 0으로 채움
                result[ch, bad_idx] = 0.0

    return result[0] if is_1d else result, int(n_bad)


def detect_and_fix_flat(
    signal: np.ndarray,
    min_flat_duration: float = 0.5,
    sample_rate: int = 500,
) -> Tuple[np.ndarray, int]:
    """
    Flat line 구간 감지 (센서 탈착, 접촉 불량).
    연속으로 동일 값이 지속되는 구간을 찾아 선형 보간.

    Args:
        signal: (C, L) or (L,)
        min_flat_duration: flat으로 판정할 최소 지속 시간 (초)
        sample_rate: 샘플레이트
    Returns:
        fixed_signal, n_flat_samples
    """
    result = signal.copy()
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    min_flat_samples = int(min_flat_duration * sample_rate)
    n_flat = 0

    for ch in range(result.shape[0]):
        # 연속 동일 값 구간 찾기
        diff = np.diff(result[ch])
        is_flat = np.abs(diff) < 1e-10

        # 연속 flat 구간 찾기
        flat_mask = np.zeros(len(result[ch]), dtype=bool)
        run_start = 0
        run_length = 0

        for i in range(len(is_flat)):
            if is_flat[i]:
                if run_length == 0:
                    run_start = i
                run_length += 1
            else:
                if run_length >= min_flat_samples:
                    flat_mask[run_start:run_start + run_length + 1] = True
                    n_flat += run_length + 1
                run_length = 0

        # 마지막 구간 처리
        if run_length >= min_flat_samples:
            flat_mask[run_start:run_start + run_length + 1] = True
            n_flat += run_length + 1

        # 보간
        if flat_mask.any():
            good_idx = np.where(~flat_mask)[0]
            bad_idx = np.where(flat_mask)[0]
            if len(good_idx) >= 2:
                interp_fn = interp1d(
                    good_idx, result[ch, good_idx],
                    kind="linear", fill_value="extrapolate",
                )
                result[ch, bad_idx] = interp_fn(bad_idx)
            else:
                result[ch, bad_idx] = 0.0

    return result[0] if is_1d else result, int(n_flat)


def clip_amplitude(
    signal: np.ndarray,
    clip_std: float = 10.0,
) -> np.ndarray:
    """
    이상치 클리핑. mean ± clip_std * std 범위 밖을 잘라냄.

    Args:
        signal: (C, L) or (L,)
        clip_std: 클리핑 범위 (표준편차 배수)
    """
    result = signal.copy()
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    for ch in range(result.shape[0]):
        mean = np.mean(result[ch])
        std = np.std(result[ch]) + 1e-8
        lower = mean - clip_std * std
        upper = mean + clip_std * std
        result[ch] = np.clip(result[ch], lower, upper)

    return result[0] if is_1d else result


def remove_baseline_wander_highpass(
    signal: np.ndarray,
    cutoff: float = 0.5,
    sample_rate: int = 500,
    order: int = 4,
) -> np.ndarray:
    """
    Baseline wander 제거 - Butterworth 고역통과 필터.
    호흡, 체동 등에 의한 저주파 드리프트를 제거.

    Args:
        signal: (C, L) or (L,)
        cutoff: 차단 주파수 (Hz). ECG: 0.5Hz, PPG: 0.1Hz 권장
        sample_rate: 샘플레이트
        order: 필터 차수
    """
    result = signal.copy()
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    nyquist = sample_rate / 2.0
    normalized_cutoff = cutoff / nyquist

    if normalized_cutoff >= 1.0:
        return result[0] if is_1d else result

    b, a = butter(order, normalized_cutoff, btype="high")

    for ch in range(result.shape[0]):
        # filtfilt: 제로 위상 지연 필터링
        try:
            result[ch] = filtfilt(b, a, result[ch], padlen=min(3 * max(len(a), len(b)), len(result[ch]) - 1))
        except ValueError:
            # 신호가 너무 짧으면 스킵
            pass

    return result[0] if is_1d else result


def remove_baseline_wander_median(
    signal: np.ndarray,
    sample_rate: int = 500,
    window_ms_1: int = 200,
    window_ms_2: int = 600,
) -> np.ndarray:
    """
    Baseline wander 제거 - 2-stage median filter 방식.
    PQRST 파형을 보존하면서 baseline만 추정하여 제거.

    이 방식이 highpass보다 ECG 형태 왜곡이 적음.

    Args:
        signal: (C, L) or (L,)
        sample_rate: 샘플레이트
        window_ms_1: 1단계 median 필터 윈도우 (QRS 폭 기준, ~200ms)
        window_ms_2: 2단계 median 필터 윈도우 (T파 폭 기준, ~600ms)
    """
    result = signal.copy()
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    # Median filter kernel size (홀수여야 함)
    kernel1 = int(sample_rate * window_ms_1 / 1000)
    kernel1 = kernel1 + 1 if kernel1 % 2 == 0 else kernel1
    kernel2 = int(sample_rate * window_ms_2 / 1000)
    kernel2 = kernel2 + 1 if kernel2 % 2 == 0 else kernel2

    for ch in range(result.shape[0]):
        # 1단계: QRS를 smoothing
        baseline1 = medfilt(result[ch], kernel_size=kernel1)
        # 2단계: T파까지 smoothing → baseline 추정
        baseline2 = medfilt(baseline1, kernel_size=kernel2)
        # 원본에서 baseline 제거
        result[ch] = result[ch] - baseline2

    return result[0] if is_1d else result


def notch_filter(
    signal: np.ndarray,
    freq: float = 50.0,
    quality_factor: float = 30.0,
    sample_rate: int = 500,
    remove_harmonics: bool = True,
) -> np.ndarray:
    """
    Powerline noise 제거 - Notch filter.

    Args:
        signal: (C, L) or (L,)
        freq: 전원 주파수 (50Hz 한국/유럽, 60Hz 미국)
        quality_factor: Q factor (높을수록 좁은 대역 제거)
        sample_rate: 샘플레이트
        remove_harmonics: True면 2차, 3차 고조파도 제거
    """
    result = signal.copy()
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    nyquist = sample_rate / 2.0

    # 기본 주파수 + 고조파
    freqs_to_remove = [freq]
    if remove_harmonics:
        for harmonic in [2, 3]:
            h_freq = freq * harmonic
            if h_freq < nyquist:
                freqs_to_remove.append(h_freq)

    for ch in range(result.shape[0]):
        for f in freqs_to_remove:
            b, a = iirnotch(f, quality_factor, sample_rate)
            try:
                result[ch] = filtfilt(b, a, result[ch])
            except ValueError:
                pass

    return result[0] if is_1d else result


def bandpass_filter(
    signal: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    sample_rate: int = 500,
    order: int = 4,
) -> np.ndarray:
    """
    Bandpass filter - ECG 관심 주파수 대역만 통과.

    표준 설정:
      - ECG 진단용:    0.05 ~ 150Hz
      - ECG 모니터링용: 0.5  ~ 40Hz  (← 기본값, 노이즈에 강건)
      - PPG:           0.1  ~ 8Hz

    Args:
        signal: (C, L) or (L,)
        lowcut: 하한 주파수 (Hz)
        highcut: 상한 주파수 (Hz)
        sample_rate: 샘플레이트
        order: 필터 차수
    """
    result = signal.copy()
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    nyquist = sample_rate / 2.0
    low = lowcut / nyquist
    high = highcut / nyquist

    # 경계값 안전 처리
    low = max(low, 0.001)
    high = min(high, 0.999)

    if low >= high:
        return result[0] if is_1d else result

    b, a = butter(order, [low, high], btype="band")

    for ch in range(result.shape[0]):
        try:
            result[ch] = filtfilt(b, a, result[ch], padlen=min(3 * max(len(a), len(b)), len(result[ch]) - 1))
        except ValueError:
            pass

    return result[0] if is_1d else result


def z_normalize(signal: np.ndarray, per_channel: bool = True) -> np.ndarray:
    """
    Z-normalization (mean=0, std=1).

    Args:
        signal: (C, L) or (L,)
        per_channel: True면 채널별 독립 정규화, False면 전체
    """
    result = signal.copy().astype(np.float32)
    is_1d = result.ndim == 1
    if is_1d:
        result = result[np.newaxis, :]

    if per_channel:
        for ch in range(result.shape[0]):
            mean = result[ch].mean()
            std = result[ch].std() + 1e-8
            result[ch] = (result[ch] - mean) / std
    else:
        mean = result.mean()
        std = result.std() + 1e-8
        result = (result - mean) / std

    return result[0] if is_1d else result


def check_signal_quality(
    signal: np.ndarray,
    sample_rate: int = 500,
    max_flat_ratio: float = 0.1,
    max_nan_ratio: float = 0.05,
    min_amplitude: float = 0.01,
    max_amplitude: float = 20.0,
) -> Tuple[bool, dict]:
    """
    신호 품질 검사. 불량 신호를 걸러내기 위한 기준.

    Args:
        signal: (C, L) or (L,) - 전처리 전 원시 신호
        sample_rate: 샘플레이트
        max_flat_ratio: flat 구간 비율 허용치
        max_nan_ratio: NaN 비율 허용치
        min_amplitude: 최소 진폭 (너무 작으면 접촉 불량)
        max_amplitude: 최대 진폭 (너무 크면 아티팩트)

    Returns:
        is_valid: 품질 통과 여부
        quality_info: 세부 품질 지표
    """
    if signal.ndim == 1:
        signal = signal[np.newaxis, :]

    L = signal.shape[1]
    issues = []

    # NaN 비율
    nan_ratio = np.isnan(signal).sum() / signal.size
    if nan_ratio > max_nan_ratio:
        issues.append(f"nan_ratio={nan_ratio:.3f}")

    # Flat 비율 (연속 동일값)
    for ch in range(signal.shape[0]):
        diff = np.abs(np.diff(signal[ch]))
        flat_ratio = (diff < 1e-10).sum() / len(diff)
        if flat_ratio > max_flat_ratio:
            issues.append(f"ch{ch}_flat_ratio={flat_ratio:.3f}")

    # 진폭 범위
    amplitude = np.nanstd(signal)
    if amplitude < min_amplitude:
        issues.append(f"low_amplitude={amplitude:.4f}")
    if amplitude > max_amplitude:
        issues.append(f"high_amplitude={amplitude:.4f}")

    # 전체 0인 경우
    if np.nanmax(np.abs(signal)) < 1e-10:
        issues.append("all_zeros")

    is_valid = len(issues) == 0

    quality_info = {
        "is_valid": is_valid,
        "nan_ratio": float(nan_ratio),
        "amplitude_std": float(amplitude),
        "issues": issues,
    }

    return is_valid, quality_info


# ═══════════════════════════════════════════════════════════════
#  Preprocessing Pipeline
# ═══════════════════════════════════════════════════════════════

class PreprocessingPipeline:
    """
    ECG/PPG 전처리 파이프라인.

    세 가지 모드:
      "standard"  - 모니터링 기준 (0.5~40Hz bandpass) → 노이즈에 강건
      "diagnostic"- 진단 기준 (0.05~150Hz bandpass) → 고주파 보존
      "minimal"   - 최소 전처리 (NaN 수정 + clipping + normalization만)

    MIT-BIH 권장: "standard" (오래된 데이터, 노이즈 많음)
    PTB-XL 권장:  "diagnostic" (상대적으로 깨끗, 진단 정보 보존)
    """

    # 모드별 기본 설정
    MODE_CONFIGS = {
        "standard": {
            "bandpass_low": 0.5,
            "bandpass_high": 40.0,
            "baseline_method": "median",   # median이 형태 보존에 유리
            "baseline_cutoff": 0.5,
            "notch_freq": 50.0,            # 한국 기준 50Hz
            "clip_std": 10.0,
            "quality_check": True,
        },
        "diagnostic": {
            "bandpass_low": 0.05,
            "bandpass_high": 150.0,
            "baseline_method": "median",
            "baseline_cutoff": 0.05,
            "notch_freq": 50.0,
            "clip_std": 10.0,
            "quality_check": True,
        },
        "minimal": {
            "bandpass_low": None,          # bandpass 안 함
            "bandpass_high": None,
            "baseline_method": None,       # baseline 제거 안 함
            "baseline_cutoff": None,
            "notch_freq": None,            # notch 안 함
            "clip_std": 10.0,
            "quality_check": False,
        },
        "ppg": {
            "bandpass_low": 0.1,
            "bandpass_high": 8.0,
            "baseline_method": "highpass",
            "baseline_cutoff": 0.1,
            "notch_freq": 50.0,
            "clip_std": 10.0,
            "quality_check": True,
        },
    }

    def __init__(
        self,
        sample_rate: int = 500,
        mode: str = "standard",
        notch_freq: Optional[float] = None,   # override용
        normalize: bool = True,
    ):
        """
        Args:
            sample_rate: 입력 신호 샘플레이트
            mode: "standard", "diagnostic", "minimal", "ppg"
            notch_freq: 전원 주파수 override (50 or 60Hz)
            normalize: 최종 Z-normalization 적용 여부
        """
        self.sample_rate = sample_rate
        self.mode = mode
        self.normalize = normalize

        if mode not in self.MODE_CONFIGS:
            raise ValueError(f"Unknown mode: {mode}. Choose from {list(self.MODE_CONFIGS.keys())}")

        self.cfg = self.MODE_CONFIGS[mode].copy()

        # Override notch freq if specified
        if notch_freq is not None:
            self.cfg["notch_freq"] = notch_freq

        # 전처리 통계
        self.stats = {
            "total_processed": 0,
            "total_rejected": 0,
            "nan_fixed": 0,
            "flat_fixed": 0,
        }

    def __call__(
        self,
        signal: np.ndarray,
        return_quality: bool = False,
    ) -> Tuple[np.ndarray, bool] | np.ndarray:
        """
        전처리 파이프라인 실행.

        Args:
            signal: (C, L) or (L,) 원시 신호
            return_quality: True면 (signal, is_valid) 튜플 반환

        Returns:
            preprocessed signal (same shape as input)
            또는 (preprocessed signal, is_valid) if return_quality=True
        """
        self.stats["total_processed"] += 1

        # ── Step 0: 품질 검사 (전처리 전) ──
        is_valid = True
        if self.cfg["quality_check"]:
            is_valid, quality_info = check_signal_quality(
                signal, self.sample_rate,
            )
            if not is_valid:
                self.stats["total_rejected"] += 1

        # ── Step 1: NaN / Inf 수정 ──
        signal, n_nan = detect_and_fix_nan(signal)
        self.stats["nan_fixed"] += n_nan

        # ── Step 2: Flat line 수정 ──
        signal, n_flat = detect_and_fix_flat(
            signal, min_flat_duration=0.5, sample_rate=self.sample_rate,
        )
        self.stats["flat_fixed"] += n_flat

        # ── Step 3: Amplitude clipping ──
        signal = clip_amplitude(signal, clip_std=self.cfg["clip_std"])

        # ── Step 4: Baseline wander 제거 ──
        if self.cfg["baseline_method"] == "median":
            signal = remove_baseline_wander_median(
                signal, sample_rate=self.sample_rate,
            )
        elif self.cfg["baseline_method"] == "highpass":
            signal = remove_baseline_wander_highpass(
                signal, cutoff=self.cfg["baseline_cutoff"],
                sample_rate=self.sample_rate,
            )

        # ── Step 5: Notch filter (powerline noise) ──
        if self.cfg["notch_freq"] is not None:
            signal = notch_filter(
                signal, freq=self.cfg["notch_freq"],
                sample_rate=self.sample_rate,
                remove_harmonics=True,
            )

        # ── Step 6: Bandpass filter ──
        if self.cfg["bandpass_low"] is not None and self.cfg["bandpass_high"] is not None:
            signal = bandpass_filter(
                signal,
                lowcut=self.cfg["bandpass_low"],
                highcut=self.cfg["bandpass_high"],
                sample_rate=self.sample_rate,
            )

        # ── Step 7: Z-normalization ──
        if self.normalize:
            signal = z_normalize(signal, per_channel=True)

        if return_quality:
            return signal, is_valid
        return signal

    def process_batch(
        self,
        signals: np.ndarray,
        reject_bad: bool = True,
        verbose: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        배치 전처리. 불량 신호 필터링 옵션 포함.

        Args:
            signals: (N, C, L) 배치
            reject_bad: True면 품질 불량 신호 제외
            verbose: 진행 상황 출력

        Returns:
            processed_signals: (M, C, L) 전처리된 신호 (M <= N)
            valid_mask: (N,) boolean - 각 신호의 유효성
        """
        N = len(signals)
        processed = []
        valid_mask = np.ones(N, dtype=bool)

        for i in range(N):
            clean, is_valid = self(signals[i], return_quality=True)

            if reject_bad and not is_valid:
                valid_mask[i] = False
                continue

            processed.append(clean)

            if verbose and (i + 1) % 2000 == 0:
                n_valid = sum(valid_mask[:i+1])
                print(f"    Preprocessed {i+1}/{N} signals ({n_valid} valid)")

        processed = np.array(processed, dtype=np.float32)

        if verbose:
            n_rejected = N - len(processed)
            print(f"    Done: {len(processed)}/{N} valid ({n_rejected} rejected)")

        return processed, valid_mask

    def get_stats(self) -> dict:
        """전처리 통계 반환."""
        return self.stats.copy()

    def describe(self) -> str:
        """현재 설정 설명."""
        lines = [
            f"Preprocessing Pipeline (mode={self.mode})",
            f"  Sample rate: {self.sample_rate}Hz",
            f"  Steps:",
            f"    1. NaN/Inf detection + linear interpolation",
            f"    2. Flat line detection + interpolation (>0.5s)",
            f"    3. Amplitude clipping (±{self.cfg['clip_std']}σ)",
        ]
        if self.cfg["baseline_method"]:
            lines.append(f"    4. Baseline wander removal ({self.cfg['baseline_method']})")
        if self.cfg["notch_freq"]:
            lines.append(f"    5. Notch filter ({self.cfg['notch_freq']}Hz + harmonics)")
        if self.cfg["bandpass_low"]:
            lines.append(f"    6. Bandpass filter ({self.cfg['bandpass_low']}~{self.cfg['bandpass_high']}Hz)")
        if self.normalize:
            lines.append(f"    7. Z-normalization (per-channel)")
        if self.cfg["quality_check"]:
            lines.append(f"    + Quality check (reject bad signals)")
        return "\n".join(lines)