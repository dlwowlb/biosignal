"""
Data Augmentation for ECG/PPG Biosignals.

10+ augmentation techniques specifically designed for physiological signals:
1.  Gaussian Noise Injection
2.  Amplitude Scaling
3.  Time Warping
4.  Random Cropping & Padding
5.  Cutout (Random Erasing)
6.  Baseline Wander Simulation
7.  Powerline Noise (50/60Hz)
8.  Signal Flipping (Inversion)
9.  Segment Permutation
10. Mixup
11. Time Masking
12. Frequency Domain Augmentation
"""
import numpy as np
import torch
from typing import Tuple, Optional


class SignalAugmentation:
    """Collection of biosignal-specific augmentations."""

    def __init__(self, config=None):
        # ECG에 안전한 3가지만 사용:
        #   1. Gaussian Noise - 센서 노이즈 시뮬레이션
        #   2. Amplitude Scaling - 리드 부착 차이 시뮬레이션
        #   3. Time Masking (약하게) - 신호 일부 dropout
        if config is not None:
            self.p_noise = config.p_noise
            self.p_scale = config.p_scale
            self.noise_std = config.noise_std
            self.scale_range = config.scale_range
        else:
            self.p_noise = 0.5
            self.p_scale = 0.5
            self.noise_std = 0.05
            self.scale_range = (0.8, 1.2)
        self.p_time_mask = 0.3
        self.time_mask_ratio = 0.1

    # ──────────────────────────────────────────────
    # 1. Gaussian Noise Injection
    # ──────────────────────────────────────────────
    @staticmethod
    def add_gaussian_noise(signal: np.ndarray, std: float = 0.05) -> np.ndarray:
        """Add random Gaussian noise to simulate sensor noise."""
        noise = np.random.normal(0, std, signal.shape)
        return signal + noise

    # ──────────────────────────────────────────────
    # 2. Amplitude Scaling
    # ──────────────────────────────────────────────
    @staticmethod
    def amplitude_scale(signal: np.ndarray, scale_range: tuple = (0.8, 1.2)) -> np.ndarray:
        """Randomly scale signal amplitude to simulate gain variations."""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        return signal * scale

    # ──────────────────────────────────────────────
    # 3. Time Warping
    # ──────────────────────────────────────────────
    @staticmethod
    def time_warp(signal: np.ndarray, warp_factor: float = 0.2) -> np.ndarray:
        """
        Non-linear time warping to simulate heart rate variability.
        Uses smooth random curve to warp the time axis.
        """
        L = signal.shape[-1]
        # Create smooth warping path
        n_knots = 4
        knot_positions = np.linspace(0, L - 1, n_knots)
        knot_displacements = np.random.uniform(-warp_factor * L / n_knots, warp_factor * L / n_knots, n_knots)
        knot_displacements[0] = 0  # Fix endpoints
        knot_displacements[-1] = 0

        # Interpolate to full length
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(knot_positions, knot_positions + knot_displacements)
        warped_indices = cs(np.arange(L))
        warped_indices = np.clip(warped_indices, 0, L - 1)

        # Apply warping per channel
        if signal.ndim == 1:
            return np.interp(np.arange(L), warped_indices, signal)
        else:
            result = np.zeros_like(signal)
            for c in range(signal.shape[0]):
                result[c] = np.interp(np.arange(L), warped_indices, signal[c])
            return result

    # ──────────────────────────────────────────────
    # 4. Random Cropping & Padding
    # ──────────────────────────────────────────────
    @staticmethod
    def random_crop(signal: np.ndarray, crop_ratio: float = 0.8) -> np.ndarray:
        """Randomly crop a segment and pad back to original length."""
        L = signal.shape[-1]
        crop_len = int(L * crop_ratio)
        start = np.random.randint(0, L - crop_len + 1)

        if signal.ndim == 1:
            cropped = signal[start:start + crop_len]
            pad_left = (L - crop_len) // 2
            pad_right = L - crop_len - pad_left
            return np.pad(cropped, (pad_left, pad_right), mode="edge")
        else:
            cropped = signal[:, start:start + crop_len]
            pad_left = (L - crop_len) // 2
            pad_right = L - crop_len - pad_left
            return np.pad(cropped, ((0, 0), (pad_left, pad_right)), mode="edge")

    # ──────────────────────────────────────────────
    # 5. Cutout (Random Erasing)
    # ──────────────────────────────────────────────
    @staticmethod
    def cutout(signal: np.ndarray, cutout_ratio: float = 0.1, n_cuts: int = 3) -> np.ndarray:
        """Zero out random segments to simulate signal dropout."""
        result = signal.copy()
        L = signal.shape[-1]
        cut_len = int(L * cutout_ratio)

        for _ in range(n_cuts):
            start = np.random.randint(0, max(1, L - cut_len))
            if result.ndim == 1:
                result[start:start + cut_len] = 0
            else:
                result[:, start:start + cut_len] = 0
        return result

    # ──────────────────────────────────────────────
    # 6. Baseline Wander Simulation
    # ──────────────────────────────────────────────
    @staticmethod
    def baseline_wander(signal: np.ndarray, amplitude: float = 0.3, sample_rate: int = 500) -> np.ndarray:
        """Add low-frequency baseline wander (common ECG artifact)."""
        L = signal.shape[-1]
        t = np.arange(L) / sample_rate
        # Random low-frequency sinusoidal drift (0.05-0.5 Hz)
        freq = np.random.uniform(0.05, 0.5)
        phase = np.random.uniform(0, 2 * np.pi)
        wander = amplitude * np.sin(2 * np.pi * freq * t + phase)

        # Add secondary harmonic for realism
        freq2 = np.random.uniform(0.1, 0.3)
        wander += amplitude * 0.3 * np.sin(2 * np.pi * freq2 * t + np.random.uniform(0, 2 * np.pi))

        if signal.ndim == 1:
            return signal + wander
        else:
            return signal + wander[np.newaxis, :]

    # ──────────────────────────────────────────────
    # 7. Powerline Noise (50/60Hz)
    # ──────────────────────────────────────────────
    @staticmethod
    def powerline_noise(
        signal: np.ndarray, freq: float = 50.0, amplitude: float = 0.02, sample_rate: int = 500
    ) -> np.ndarray:
        """Add powerline interference noise."""
        L = signal.shape[-1]
        t = np.arange(L) / sample_rate
        noise_amp = np.random.uniform(0.005, amplitude)
        noise = noise_amp * np.sin(2 * np.pi * freq * t + np.random.uniform(0, 2 * np.pi))

        if signal.ndim == 1:
            return signal + noise
        else:
            return signal + noise[np.newaxis, :]

    # ──────────────────────────────────────────────
    # 8. Signal Flipping (Inversion)
    # ──────────────────────────────────────────────
    @staticmethod
    def flip(signal: np.ndarray) -> np.ndarray:
        """Invert signal polarity (simulates lead reversal)."""
        return -signal

    # ──────────────────────────────────────────────
    # 9. Segment Permutation
    # ──────────────────────────────────────────────
    @staticmethod
    def segment_permutation(signal: np.ndarray, n_segments: int = 5) -> np.ndarray:
        """Randomly permute signal segments (maintains local structure)."""
        L = signal.shape[-1]
        seg_len = L // n_segments
        indices = np.arange(n_segments)
        np.random.shuffle(indices)

        if signal.ndim == 1:
            segments = [signal[i * seg_len:(i + 1) * seg_len] for i in indices]
            remainder = signal[n_segments * seg_len:]
            return np.concatenate(segments + [remainder])
        else:
            segments = [signal[:, i * seg_len:(i + 1) * seg_len] for i in indices]
            remainder = signal[:, n_segments * seg_len:]
            return np.concatenate(segments + [remainder], axis=1)

    # ──────────────────────────────────────────────
    # 10. Mixup
    # ──────────────────────────────────────────────
    @staticmethod
    def mixup(
        signal1: np.ndarray, signal2: np.ndarray,
        label1: int, label2: int,
        alpha: float = 0.4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mixup augmentation: blend two signals and their labels.
        Returns mixed signal and soft label vector.
        """
        lam = np.random.beta(alpha, alpha)
        mixed_signal = lam * signal1 + (1 - lam) * signal2
        mixed_label = np.array([lam, 1 - lam])  # weights for label1, label2
        return mixed_signal, mixed_label

    # ──────────────────────────────────────────────
    # 11. Time Masking
    # ──────────────────────────────────────────────
    @staticmethod
    def time_masking(signal: np.ndarray, mask_ratio: float = 0.15) -> np.ndarray:
        """Mask random contiguous time segments with mean value."""
        result = signal.copy()
        L = signal.shape[-1]
        mask_len = int(L * mask_ratio)
        start = np.random.randint(0, max(1, L - mask_len))
        mean_val = signal.mean()

        if result.ndim == 1:
            result[start:start + mask_len] = mean_val
        else:
            result[:, start:start + mask_len] = mean_val
        return result

    # ──────────────────────────────────────────────
    # 12. Frequency Domain Augmentation
    # ──────────────────────────────────────────────
    @staticmethod
    def frequency_dropout(signal: np.ndarray, dropout_ratio: float = 0.1) -> np.ndarray:
        """
        Randomly drop frequency components.
        Converts to frequency domain, zeros out random bands, converts back.
        """
        if signal.ndim == 1:
            fft = np.fft.rfft(signal)
            n_freq = len(fft)
            n_drop = int(n_freq * dropout_ratio)
            drop_indices = np.random.choice(n_freq, n_drop, replace=False)
            fft[drop_indices] = 0
            return np.fft.irfft(fft, n=len(signal))
        else:
            result = np.zeros_like(signal)
            for c in range(signal.shape[0]):
                fft = np.fft.rfft(signal[c])
                n_freq = len(fft)
                n_drop = int(n_freq * dropout_ratio)
                drop_indices = np.random.choice(n_freq, n_drop, replace=False)
                fft[drop_indices] = 0
                result[c] = np.fft.irfft(fft, n=signal.shape[1])
            return result

    # ──────────────────────────────────────────────
    # Composite Augmentation Pipeline
    # ──────────────────────────────────────────────
    def __call__(self, signal: np.ndarray, sample_rate: int = 500) -> np.ndarray:
        """
        Apply augmentation (ECG-safe 3가지만).

        Args:
            signal: (C, L) or (L,) numpy array
            sample_rate: sampling rate in Hz

        Returns:
            augmented signal of same shape
        """
        aug = signal.copy()

        # 1. Gaussian Noise
        if np.random.random() < self.p_noise:
            aug = self.add_gaussian_noise(aug, self.noise_std)

        # 2. Amplitude Scaling
        if np.random.random() < self.p_scale:
            aug = self.amplitude_scale(aug, self.scale_range)

        # 3. Time Masking (약하게 - 10% 구간을 mean으로)
        if np.random.random() < self.p_time_mask:
            aug = self.time_masking(aug, mask_ratio=self.time_mask_ratio)

        return aug

    def generate_contrastive_pair(self, signal: np.ndarray, sample_rate: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate two different augmented views of the same signal
        for contrastive learning.
        """
        view1 = self(signal, sample_rate)
        view2 = self(signal, sample_rate)
        return view1, view2


class BatchAugmentation:
    """Batch-level augmentations (Mixup, CutMix)."""

    @staticmethod
    def batch_mixup(
        signals: torch.Tensor,
        labels: torch.Tensor,
        alpha: float = 0.4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Apply mixup to a batch of signals.

        Args:
            signals: (B, C, L)
            labels: (B,) integer labels
            alpha: Beta distribution parameter

        Returns:
            mixed_signals, labels_a, labels_b, lambda
        """
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        B = signals.size(0)
        index = torch.randperm(B, device=signals.device)

        mixed = lam * signals + (1 - lam) * signals[index]
        return mixed, labels, labels[index], lam

    @staticmethod
    def cutmix_1d(
        signals: torch.Tensor,
        labels: torch.Tensor,
        alpha: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        1D CutMix: cut and paste signal segments between samples.

        Args:
            signals: (B, C, L)
            labels: (B,) integer labels
            alpha: Beta distribution parameter

        Returns:
            mixed_signals, labels_a, labels_b, lambda
        """
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        B = signals.size(0)
        L = signals.size(-1)
        index = torch.randperm(B, device=signals.device)

        cut_len = int(L * (1 - lam))
        start = np.random.randint(0, max(1, L - cut_len))

        mixed = signals.clone()
        mixed[:, :, start:start + cut_len] = signals[index, :, start:start + cut_len]

        # Adjust lambda based on actual mixed ratio
        lam = 1 - cut_len / L

        return mixed, labels, labels[index], lam


class GPUAugmentation:
    """
    GPU에서 직접 수행하는 데이터 증강 (Contrastive pair 생성용).
    ECG-safe 3가지만: Noise, Scaling, Time Masking.
    """

    def __init__(
        self,
        p_noise: float = 0.5,
        p_scale: float = 0.5,
        p_time_mask: float = 0.3,
        noise_std: float = 0.05,
        scale_range: tuple = (0.8, 1.2),
        time_mask_ratio: float = 0.1,
    ):
        self.p_noise = p_noise
        self.p_scale = p_scale
        self.p_time_mask = p_time_mask
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.time_mask_ratio = time_mask_ratio

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        aug = x.clone()

        # 1. Gaussian Noise
        if self.p_noise > 0:
            mask = torch.rand(B, device=x.device) < self.p_noise
            aug = torch.where(mask.view(B, 1, 1), aug + torch.randn_like(aug) * self.noise_std, aug)

        # 2. Amplitude Scaling
        if self.p_scale > 0:
            mask = torch.rand(B, device=x.device) < self.p_scale
            scales = torch.empty(B, 1, 1, device=x.device).uniform_(self.scale_range[0], self.scale_range[1])
            aug = torch.where(mask.view(B, 1, 1), aug * scales, aug)

        # 3. Time Masking (약하게 - 10% 구간을 mean으로)
        if self.p_time_mask > 0:
            mask_len = int(L * self.time_mask_ratio)
            if mask_len > 0:
                mask = torch.rand(B, device=x.device) < self.p_time_mask
                starts = torch.randint(0, max(1, L - mask_len), (B,), device=x.device)
                mean_vals = aug.mean(dim=-1, keepdim=True)
                for i in range(B):
                    if mask[i]:
                        aug[i, :, starts[i]:starts[i] + mask_len] = mean_vals[i]
        return aug

    @torch.no_grad()
    def generate_contrastive_pair(self, x: torch.Tensor):
        return self(x), self(x)