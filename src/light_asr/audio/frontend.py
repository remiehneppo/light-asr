"""Bit-exact DSP Front-end + 80-dim Log-Mel (40-7600Hz) + Global CMVN / PCEN.

Designed to match the C++17 runtime (`cpp/src/dsp_frontend.cpp`) within < 1e-4:
  1. DC offset removal (1st-order HPF / mean subtraction)
  2. 2nd-order Butterworth IIR High-Pass Filter @ 60Hz (removes 50Hz VN mains hum & wind)
  3. Soft Peak Limiter (tanh knee above 0.90 to avoid clipping harmonic distortion on F0)
  4. Standard 80-dim Log-Mel [40, 7600] Hz, 25ms Hann window (400 samples), 10ms hop (160),
     n_fft=512 -> 16 filters <= 500Hz with ZERO empty filters.
  5. Normalization: Global Static CMVN (default, foldable into NPU INT8 input quantization)
     or causal PCEN for noisy/far-field IoT environments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, lfilter


@dataclass
class AudioFrontendConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400     # 25ms
    hop_length: int = 160     # 10ms
    n_mels: int = 80
    f_min: float = 40.0
    f_max: float = 7600.0
    hpf_cutoff_hz: float = 60.0
    enable_dsp: bool = True
    norm_type: str = "global_cmvn"  # global_cmvn | pcen | none
    log_eps: float = 1e-6
    # PCEN defaults (Wang et al., 2017)
    pcen_s: float = 0.025
    pcen_alpha: float = 0.98
    pcen_delta: float = 2.0
    pcen_r: float = 0.5
    pcen_eps: float = 1e-6


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def compute_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    f_min: float = 40.0,
    f_max: float = 7600.0,
) -> np.ndarray:
    """Slaney/HTK-style triangular Mel filterbank [n_mels, n_fft // 2 + 1] with zero empty bins."""
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_bins, dtype=np.float64)

    mel_min = float(hz_to_mel(f_min))
    mel_max = float(hz_to_mel(f_max))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        # Rising slope
        left_mask = (fft_freqs > fl) & (fft_freqs <= fc)
        if fc > fl:
            fb[m, left_mask] = (fft_freqs[left_mask] - fl) / (fc - fl)
        # Falling slope
        right_mask = (fft_freqs > fc) & (fft_freqs < fr)
        if fr > fc:
            fb[m, right_mask] = (fr - fft_freqs[right_mask]) / (fr - fc)
        # Ensure no empty filter even on coarse grids (snap nearest FFT bin)
        if fb[m].sum() <= 0.0:
            nearest = int(np.argmin(np.abs(fft_freqs - fc)))
            fb[m, nearest] = 1.0

    # Area normalization (Slaney)
    enorm = 2.0 / np.maximum(hz_pts[2 : n_mels + 2] - hz_pts[:n_mels], 1e-6)
    fb *= enorm[:, None]
    return fb.astype(np.float32)


def soft_peak_limiter(wav: np.ndarray, knee: float = 0.90) -> np.ndarray:
    """Smooth soft-knee peak limiter preventing hard clipping distortion."""
    abs_x = np.abs(wav)
    over = abs_x > knee
    if not np.any(over):
        return wav
    out = wav.copy()
    sign = np.sign(wav[over])
    excess = (abs_x[over] - knee) / (1.0 - knee)
    out[over] = sign * (knee + (1.0 - knee) * np.tanh(excess))
    return out


class StreamingAudioFrontend:
    """Offline and streaming feature extraction with identical numerical outputs."""

    def __init__(
        self,
        cfg: AudioFrontendConfig | None = None,
        cmvn_mean: np.ndarray | None = None,
        cmvn_std: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg or AudioFrontendConfig()
        c = self.cfg
        self.window = np.hanning(c.win_length + 1)[:-1].astype(np.float32)  # periodic Hann
        self.mel_fb = compute_mel_filterbank(
            sample_rate=c.sample_rate,
            n_fft=c.n_fft,
            n_mels=c.n_mels,
            f_min=c.f_min,
            f_max=c.f_max,
        )
        # 2nd-order Butterworth HPF @ 60Hz (biquad coefficients shared with C++ runtime)
        self.hpf_b, self.hpf_a = butter(
            2, c.hpf_cutoff_hz / (0.5 * c.sample_rate), btype="highpass"
        )
        self.hpf_b = self.hpf_b.astype(np.float64)
        self.hpf_a = self.hpf_a.astype(np.float64)

        self.cmvn_mean = (
            cmvn_mean.astype(np.float32)
            if cmvn_mean is not None
            else np.zeros((c.n_mels, 1), dtype=np.float32)
        )
        self.cmvn_std = (
            cmvn_std.astype(np.float32)
            if cmvn_std is not None
            else np.ones((c.n_mels, 1), dtype=np.float32)
        )

    def apply_dsp(self, wav: np.ndarray) -> np.ndarray:
        """Apply causal HPF (removes DC + 50Hz hum) + soft peak limiter."""
        x = np.asarray(wav, dtype=np.float32)
        if not self.cfg.enable_dsp or x.size == 0:
            return x
        y = lfilter(self.hpf_b, self.hpf_a, x.astype(np.float64)).astype(np.float32)
        return soft_peak_limiter(y)

    def extract_mel_energy(self, wav: np.ndarray) -> np.ndarray:
        """Extract raw Mel filterbank energies [n_mels, T] using exact causal framing."""
        c = self.cfg
        if wav.size < c.win_length:
            wav = np.pad(wav, (0, c.win_length - wav.size))
        n_frames = 1 + (wav.size - c.win_length) // c.hop_length
        # Strided frame extraction [n_frames, win_length]
        strides = (wav.strides[0] * c.hop_length, wav.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            wav, shape=(n_frames, c.win_length), strides=strides
        )
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=c.n_fft, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # [T, n_fft//2+1]
        mel_e = self.mel_fb @ power.T  # [n_mels, T]
        return np.maximum(mel_e, 0.0)

    def normalize(self, mel_energy: np.ndarray) -> np.ndarray:
        """Apply Log + Global CMVN or causal PCEN -> [n_mels, T]."""
        c = self.cfg
        if c.norm_type == "pcen":
            return self._apply_pcen(mel_energy)
        log_mel = np.log(mel_energy + c.log_eps).astype(np.float32)
        if c.norm_type == "global_cmvn":
            return (log_mel - self.cmvn_mean) / np.maximum(self.cmvn_std, 1e-5)
        return log_mel

    def _apply_pcen(
        self, mel_energy: np.ndarray, init_smooth: np.ndarray | None = None
    ) -> np.ndarray:
        c = self.cfg
        n_mels, t = mel_energy.shape
        m = np.zeros((n_mels, t), dtype=np.float32)
        prev = mel_energy[:, 0] if init_smooth is None else init_smooth
        s = c.pcen_s
        for i in range(t):
            prev = (1.0 - s) * prev + s * mel_energy[:, i]
            m[:, i] = prev
        agc = mel_energy / ((c.pcen_eps + m) ** c.pcen_alpha)
        pcen = (agc + c.pcen_delta) ** c.pcen_r - (c.pcen_delta ** c.pcen_r)
        return pcen.astype(np.float32)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        """Full-utterance frontend: wav [N] -> features [80, T]."""
        clean = self.apply_dsp(wav)
        mel_e = self.extract_mel_energy(clean)
        return self.normalize(mel_e)


class IncrementalMelExtractor:
    """Streaming incremental frontend computing ONLY new frames per hop (zero recomputation).

    Maintains:
      - Causal IIR HPF state (2 floats)
      - Tail PCM sample buffer (win_length - hop_length = 240 samples)
      - Causal PCEN smoother state (80 floats, if PCEN enabled)
    """

    def __init__(self, frontend: StreamingAudioFrontend) -> None:
        self.fe = frontend
        self.cfg = frontend.cfg
        self.reset()

    def reset(self) -> None:
        self._hpf_zi = np.zeros(max(len(self.fe.hpf_a), len(self.fe.hpf_b)) - 1, dtype=np.float64)
        self._pcm_buf = np.zeros(0, dtype=np.float32)
        self._pcen_state: np.ndarray | None = None
        self._first_frame = True

    def push_pcm(self, pcm_chunk: np.ndarray) -> np.ndarray:
        """Push new PCM samples (float32 [-1, 1]) and return newly completed [80, T_new] frames."""
        c = self.cfg
        x = np.asarray(pcm_chunk, dtype=np.float32)
        if x.size == 0:
            return np.zeros((c.n_mels, 0), dtype=np.float32)

        if c.enable_dsp:
            y, self._hpf_zi = lfilter(
                self.fe.hpf_b, self.fe.hpf_a, x.astype(np.float64), zi=self._hpf_zi
            )
            x = soft_peak_limiter(y.astype(np.float32))

        self._pcm_buf = np.concatenate([self._pcm_buf, x])
        if self._pcm_buf.size < c.win_length:
            return np.zeros((c.n_mels, 0), dtype=np.float32)

        n_frames = 1 + (self._pcm_buf.size - c.win_length) // c.hop_length
        strides = (self._pcm_buf.strides[0] * c.hop_length, self._pcm_buf.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            self._pcm_buf, shape=(n_frames, c.win_length), strides=strides
        )
        windowed = frames * self.fe.window[None, :]
        spec = np.fft.rfft(windowed, n=c.n_fft, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel_e = np.maximum(self.fe.mel_fb @ power.T, 0.0)

        # Advance PCM buffer keeping remaining tail
        consumed = n_frames * c.hop_length
        self._pcm_buf = self._pcm_buf[consumed:].copy()

        if c.norm_type == "pcen":
            n_mels, t = mel_e.shape
            m = np.zeros((n_mels, t), dtype=np.float32)
            prev = mel_e[:, 0] if self._pcen_state is None else self._pcen_state
            s = c.pcen_s
            for i in range(t):
                prev = (1.0 - s) * prev + s * mel_e[:, i]
                m[:, i] = prev
            self._pcen_state = prev.copy()
            agc = mel_e / ((c.pcen_eps + m) ** c.pcen_alpha)
            return ((agc + c.pcen_delta) ** c.pcen_r - (c.pcen_delta ** c.pcen_r)).astype(
                np.float32
            )

        log_mel = np.log(mel_e + c.log_eps).astype(np.float32)
        if c.norm_type == "global_cmvn":
            return (log_mel - self.fe.cmvn_mean) / np.maximum(self.fe.cmvn_std, 1e-5)
        return log_mel


def compute_global_cmvn(
    audio_paths: list[str],
    cfg: AudioFrontendConfig | None = None,
    max_utts: int = 3000,
    save_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute global static Log-Mel mean & std [80, 1] across training utterances."""
    from pathlib import Path

    from light_asr.data.segment_audio import load_audio_16k_mono

    c = cfg or AudioFrontendConfig(norm_type="none")
    raw_cfg = AudioFrontendConfig(
        sample_rate=c.sample_rate,
        n_fft=c.n_fft,
        win_length=c.win_length,
        hop_length=c.hop_length,
        n_mels=c.n_mels,
        f_min=c.f_min,
        f_max=c.f_max,
        hpf_cutoff_hz=c.hpf_cutoff_hz,
        enable_dsp=c.enable_dsp,
        norm_type="none",
        log_eps=c.log_eps,
    )
    fe = StreamingAudioFrontend(raw_cfg)

    step = max(1, len(audio_paths) // max_utts)
    sampled = audio_paths[::step][:max_utts]

    sum_x = np.zeros(c.n_mels, dtype=np.float64)
    sum_x2 = np.zeros(c.n_mels, dtype=np.float64)
    total_frames = 0

    for p in sampled:
        try:
            wav = load_audio_16k_mono(p, target_sr=c.sample_rate)
            lm = fe(wav).astype(np.float64)  # [80, T]
            sum_x += lm.sum(axis=1)
            sum_x2 += (lm * lm).sum(axis=1)
            total_frames += lm.shape[1]
        except (OSError, RuntimeError, ValueError):
            pass

    mean = (sum_x / max(1, total_frames)).astype(np.float32).reshape(c.n_mels, 1)
    var = (sum_x2 / max(1, total_frames)) - (mean.reshape(-1).astype(np.float64) ** 2)
    std = np.sqrt(np.maximum(var, 1e-4)).astype(np.float32).reshape(c.n_mels, 1)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, mean=mean, std=std)
    return mean, std


def load_cmvn(path: str | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not path:
        return None, None
    data = np.load(path)
    return data["mean"].astype(np.float32), data["std"].astype(np.float32)
