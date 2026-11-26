"""Online waveform & spectrogram augmentations for Clean-Teacher / Noisy-Student KD."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly


class SpecAugment:
    """Frequency & time masking on [80, T] or [B, 1, 80, T] Mel spectrograms."""

    def __init__(
        self,
        freq_mask_param: int = 15,
        num_freq_masks: int = 2,
        time_mask_param: int = 20,
        num_time_masks: int = 2,
    ) -> None:
        self.freq_mask_param = freq_mask_param
        self.num_freq_masks = num_freq_masks
        self.time_mask_param = time_mask_param
        self.num_time_masks = num_time_masks

    def __call__(self, mel: torch.Tensor) -> torch.Tensor:
        out = mel.clone()
        n_mels, t = out.shape[-2], out.shape[-1]
        for _ in range(self.num_freq_masks):
            f = random.randint(0, min(self.freq_mask_param, n_mels))
            if f > 0:
                f0 = random.randint(0, n_mels - f)
                out[..., f0 : f0 + f, :] = 0.0
        for _ in range(self.num_time_masks):
            tm = random.randint(0, min(self.time_mask_param, max(1, t // 5)))
            if tm > 0 and t > tm:
                t0 = random.randint(0, t - tm)
                out[..., :, t0 : t0 + tm] = 0.0
        return out


class AudioAugmenter:
    """Waveform-level augmentations (Gain, MUSAN additive noise, RIR reverb, Speed perturb)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        gain_db_range: tuple[float, float] = (-15.0, 15.0),
        noise_dir: str | Path | None = None,
        noise_prob: float = 0.6,
        snr_db_range: tuple[float, float] = (0.0, 20.0),
        rir_dir: str | Path | None = None,
        reverb_prob: float = 0.3,
        speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1),
    ) -> None:
        self.sr = sample_rate
        self.gain_db_range = gain_db_range
        self.noise_prob = noise_prob
        self.snr_db_range = snr_db_range
        self.reverb_prob = reverb_prob
        self.speed_factors = speed_factors
        self.noise_files = self._scan_audio(noise_dir)
        self.rir_files = self._scan_audio(rir_dir)

    @staticmethod
    def _scan_audio(root: str | Path | None) -> list[Path]:
        if root is None:
            return []
        p = Path(root)
        if not p.exists():
            return []
        return [f for f in p.rglob("*") if f.suffix.lower() in {".wav", ".flac"}]

    def apply_speed_perturb(self, wav: np.ndarray) -> tuple[np.ndarray, float]:
        factor = random.choice(self.speed_factors)
        if abs(factor - 1.0) < 1e-3:
            return wav, 1.0
        up = 100
        down = round(100 * factor)
        return resample_poly(wav, up, down).astype(np.float32), factor

    def apply_noise_and_reverb(self, wav: np.ndarray) -> np.ndarray:
        """Apply student-only corruptions WITHOUT changing temporal alignment vs clean teacher."""
        out = wav.astype(np.float32).copy()

        # 1. Room Impulse Response (reverb)
        if self.rir_files and random.random() < self.reverb_prob:
            rir, _ = sf.read(random.choice(self.rir_files), dtype="float32")
            if rir.ndim > 1:
                rir = rir[:, 0]
            rir = rir / (np.linalg.norm(rir) + 1e-8)
            peak_idx = int(np.argmax(np.abs(rir)))
            conv = fftconvolve(out, rir, mode="full")
            out = conv[peak_idx : peak_idx + out.size].astype(np.float32)

        # 2. Additive noise (real MUSAN file if present, else gentle colored/white noise fallback)
        if random.random() < self.noise_prob:
            snr_db = random.uniform(*self.snr_db_range)
            if self.noise_files:
                noise, _ = sf.read(random.choice(self.noise_files), dtype="float32")
                if noise.ndim > 1:
                    noise = noise[:, 0]
                if noise.size < out.size:
                    reps = int(np.ceil(out.size / max(1, noise.size)))
                    noise = np.tile(noise, reps)
                start = random.randint(0, max(0, noise.size - out.size))
                noise = noise[start : start + out.size]
            else:
                noise = np.random.randn(out.size).astype(np.float32)

            sig_rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
            noi_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-8)
            target_noi_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            out = out + noise * (target_noi_rms / noi_rms)

        # 3. Random Volume/Gain (±15dB for Global Static CMVN robustness)
        gain_db = random.uniform(*self.gain_db_range)
        out = out * float(10.0 ** (gain_db / 20.0))
        return np.clip(out, -1.0, 1.0).astype(np.float32)
