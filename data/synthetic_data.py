"""
Synthetic ECG/PPG Data Generator.
Generates realistic-looking synthetic biosignals for demonstration and testing.
For production, replace with real datasets (PhysioNet, MIMIC-III, etc.)
"""
import numpy as np
from typing import Tuple, Optional


class SyntheticECGGenerator:
    """
    Generate synthetic ECG signals using a simplified McSharry model.
    Produces realistic-looking PQRST waveforms with configurable parameters.
    """

    def __init__(self, sample_rate: int = 500, duration: float = 10.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_samples = int(sample_rate * duration)

    def _generate_beat(self, heart_rate: float = 72.0) -> np.ndarray:
        """Generate a single heartbeat PQRST complex."""
        rr_interval = 60.0 / heart_rate
        n_samples = int(rr_interval * self.sample_rate)
        t = np.linspace(0, rr_interval, n_samples)

        # Simplified PQRST using Gaussian functions
        beat = np.zeros(n_samples)

        # P wave
        p_center = 0.15 * rr_interval
        beat += 0.15 * np.exp(-((t - p_center) ** 2) / (2 * (0.015 * rr_interval) ** 2))

        # Q wave
        q_center = 0.35 * rr_interval
        beat -= 0.1 * np.exp(-((t - q_center) ** 2) / (2 * (0.005 * rr_interval) ** 2))

        # R wave (dominant)
        r_center = 0.38 * rr_interval
        beat += 1.0 * np.exp(-((t - r_center) ** 2) / (2 * (0.008 * rr_interval) ** 2))

        # S wave
        s_center = 0.42 * rr_interval
        beat -= 0.2 * np.exp(-((t - s_center) ** 2) / (2 * (0.006 * rr_interval) ** 2))

        # T wave
        t_center = 0.6 * rr_interval
        beat += 0.3 * np.exp(-((t - t_center) ** 2) / (2 * (0.025 * rr_interval) ** 2))

        return beat

    def generate(
        self,
        heart_rate: float = 72.0,
        hrv_std: float = 5.0,
        noise_level: float = 0.02,
        label: int = 0,
    ) -> np.ndarray:
        """
        Generate a full synthetic ECG signal.

        Args:
            heart_rate: mean heart rate in BPM
            hrv_std: heart rate variability (std of RR intervals in BPM)
            noise_level: additive Gaussian noise
            label: class label (affects waveform morphology)

        Returns:
            signal: (1, n_samples) ECG signal
        """
        signal = []
        current_hr = heart_rate

        while len(signal) < self.n_samples:
            # Heart rate variability
            current_hr = heart_rate + np.random.normal(0, hrv_std)
            current_hr = np.clip(current_hr, 40, 180)

            beat = self._generate_beat(current_hr)

            # Apply morphological changes based on label
            beat = self._apply_label_morphology(beat, label)
            signal.extend(beat.tolist())

        signal = np.array(signal[:self.n_samples])
        signal += np.random.normal(0, noise_level, self.n_samples)
        return signal.reshape(1, -1)

    def _apply_label_morphology(self, beat: np.ndarray, label: int) -> np.ndarray:
        """Apply disease-specific morphological changes."""
        if label == 0:  # Normal
            return beat
        elif label == 1:  # AFib - irregular rhythm, no P wave
            # Reduce P wave and add fibrillatory baseline
            n = len(beat)
            t = np.linspace(0, 1, n)
            beat[:int(n * 0.3)] *= 0.2  # suppress P wave
            beat += 0.05 * np.sin(2 * np.pi * np.random.uniform(4, 8) * t)
            return beat
        elif label == 2:  # AV Block - prolonged PR interval
            n = len(beat)
            # Shift R wave later
            shift = int(n * 0.05)
            shifted = np.zeros(n)
            shifted[shift:] = beat[:n - shift]
            return shifted
        elif label == 3:  # LBBB - widened QRS
            n = len(beat)
            # Broaden QRS by stretching the middle portion
            mid_start = int(n * 0.3)
            mid_end = int(n * 0.5)
            stretch_factor = 1.5
            mid = beat[mid_start:mid_end]
            stretched = np.interp(
                np.linspace(0, len(mid), int(len(mid) * stretch_factor)),
                np.arange(len(mid)),
                mid,
            )
            result = np.concatenate([beat[:mid_start], stretched, beat[mid_end:]])
            return result[:n] if len(result) >= n else np.pad(result, (0, n - len(result)))
        elif label == 4:  # RBBB - notched R wave
            n = len(beat)
            r_peak = np.argmax(beat)
            # Add secondary peak (notching)
            secondary = 0.4 * np.exp(-((np.arange(n) - r_peak - int(n * 0.03)) ** 2) / (2 * (n * 0.008) ** 2))
            beat += secondary
            return beat
        return beat


class SyntheticPPGGenerator:
    """Generate synthetic PPG (Photoplethysmography) signals."""

    def __init__(self, sample_rate: int = 125, duration: float = 10.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_samples = int(sample_rate * duration)

    def generate(
        self,
        heart_rate: float = 72.0,
        spo2: float = 98.0,
        noise_level: float = 0.02,
        label: int = 0,
    ) -> np.ndarray:
        """
        Generate synthetic PPG signal.

        Args:
            heart_rate: mean heart rate
            spo2: blood oxygen saturation (affects waveform)
            noise_level: additive noise
            label: 0=Normal, 1=Obstructive apnea, 2=Central apnea
        """
        t = np.arange(self.n_samples) / self.sample_rate
        freq = heart_rate / 60.0

        # Base PPG waveform (systolic + diastolic peaks)
        systolic = np.sin(2 * np.pi * freq * t) ** 2
        diastolic = 0.3 * np.sin(2 * np.pi * freq * t + np.pi * 0.6) ** 2

        signal = systolic + diastolic

        # Add dicrotic notch
        notch_phase = 2 * np.pi * freq * t + np.pi * 0.4
        signal -= 0.15 * np.exp(-((notch_phase % (2 * np.pi) - np.pi) ** 2) / 0.3)

        # Apply label-specific modifications
        if label == 1:  # Obstructive apnea - periodic desaturation
            apnea_period = np.random.uniform(15, 30)  # seconds
            envelope = 1 - 0.3 * np.sin(2 * np.pi * t / apnea_period) ** 4
            signal *= envelope
        elif label == 2:  # Central apnea - amplitude modulation
            central_period = np.random.uniform(20, 40)
            envelope = 0.5 + 0.5 * np.cos(2 * np.pi * t / central_period)
            signal *= envelope

        # SpO2 effect on amplitude
        signal *= spo2 / 100.0

        # Add noise
        signal += np.random.normal(0, noise_level, self.n_samples)

        return signal.reshape(1, -1)


class SyntheticDatasetGenerator:
    """Generate complete synthetic datasets for training/testing."""

    def __init__(self, ecg_config=None, ppg_config=None):
        self.ecg_gen = SyntheticECGGenerator(
            sample_rate=ecg_config.get("sample_rate", 500) if ecg_config else 500,
            duration=ecg_config.get("duration", 10.0) if ecg_config else 10.0,
        )
        self.ppg_gen = SyntheticPPGGenerator(
            sample_rate=ppg_config.get("sample_rate", 125) if ppg_config else 125,
            duration=ppg_config.get("duration", 10.0) if ppg_config else 10.0,
        )

    def generate_arrhythmia_dataset(
        self,
        n_samples_per_class: int = 200,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate arrhythmia classification dataset.
        Classes: Normal(0), AFib(1), AV_Block(2), LBBB(3), RBBB(4)
        """
        signals, labels = [], []
        class_names = ["Normal", "AFib", "AV_Block", "LBBB", "RBBB"]

        for label in range(5):
            for _ in range(n_samples_per_class):
                hr = np.random.normal(72, 15)
                sig = self.ecg_gen.generate(
                    heart_rate=np.clip(hr, 50, 120),
                    hrv_std=10 if label == 1 else 5,
                    noise_level=np.random.uniform(0.01, 0.05),
                    label=label,
                )
                signals.append(sig)
                labels.append(label)

        signals = np.concatenate(signals, axis=0)[:, np.newaxis, :]  # (N, 1, L)
        labels = np.array(labels)

        # Shuffle
        idx = np.random.permutation(len(labels))
        return signals[idx], labels[idx]

    def generate_apnea_dataset(
        self,
        n_samples_per_class: int = 200,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate sleep apnea dataset from PPG.
        Classes: Normal(0), Obstructive(1), Central(2)
        """
        signals, labels = [], []

        for label in range(3):
            for _ in range(n_samples_per_class):
                hr = np.random.normal(65, 10)
                spo2 = 98 if label == 0 else np.random.uniform(85, 95)
                sig = self.ppg_gen.generate(
                    heart_rate=np.clip(hr, 45, 100),
                    spo2=spo2,
                    noise_level=np.random.uniform(0.01, 0.04),
                    label=label,
                )
                signals.append(sig)
                labels.append(label)

        signals = np.concatenate(signals, axis=0)[:, np.newaxis, :]
        labels = np.array(labels)

        idx = np.random.permutation(len(labels))
        return signals[idx], labels[idx]

    def generate_pretraining_dataset(
        self,
        n_ecg: int = 1000,
        n_ppg: int = 500,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate mixed ECG/PPG dataset for self-supervised pre-training.
        Returns signals and signal_type indicators (0=ECG, 1=PPG).
        """
        signals, types = [], []

        # ECG signals (various conditions)
        for _ in range(n_ecg):
            hr = np.random.normal(72, 20)
            label = np.random.randint(0, 5)
            sig = self.ecg_gen.generate(heart_rate=np.clip(hr, 40, 150), label=label)
            signals.append(sig)
            types.append(0)

        # PPG signals
        for _ in range(n_ppg):
            hr = np.random.normal(72, 15)
            label = np.random.randint(0, 3)
            sig = self.ppg_gen.generate(heart_rate=np.clip(hr, 45, 120), label=label)
            # Resample PPG to match ECG length
            from scipy.signal import resample
            sig_resampled = resample(sig, self.ecg_gen.n_samples, axis=-1)
            signals.append(sig_resampled)
            types.append(1)

        signals = np.concatenate(signals, axis=0)[:, np.newaxis, :]
        types = np.array(types)

        idx = np.random.permutation(len(types))
        return signals[idx], types[idx]
