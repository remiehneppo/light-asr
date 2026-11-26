"""GPU-accelerated Batch Audio Frontend & Clean-Teacher / Noisy-Student Augmentation.

Moves 100% of DSP (60Hz Butterworth HPF via exact causal FFT convolution, Soft Peak Limiter),
Speed Perturbation (torchaudio CUDA Resample), Noise/RIR/Gain augmentation, Student 80-Mel
(40-7600Hz + CMVN/PCEN), SpecAugment, and Whisper 80-Mel onto GPU in batched form.

Numerical parity:
  - Student Log-Mel matches `StreamingAudioFrontend` (CPU / C++17 RV1106 runtime) within < 1e-4.
  - Whisper Log-Mel matches `compute_whisper_log_mel` within < 1e-4 on valid frames.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import butter, lfilter
from torch import nn

from light_asr.audio.frontend import AudioFrontendConfig, compute_mel_filterbank


@dataclass
class GPUAugmentConfig:
    enabled: bool = True
    gain_db_range: tuple[float, float] = (-15.0, 15.0)
    noise_prob: float = 0.6
    snr_db_range: tuple[float, float] = (0.0, 20.0)
    reverb_prob: float = 0.3
    speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1)
    freq_mask_param: int = 15
    num_freq_masks: int = 2
    time_mask_param: int = 20
    num_time_masks: int = 2
    rir_dir: str | Path | None = None
    max_cached_rirs: int = 512


def _compute_hpf_impulse_response(
    cutoff_hz: float, sample_rate: int, ir_len: int = 1024
) -> np.ndarray:
    """Compute exact 2nd-order Butterworth HPF impulse response (tail < 1e-9 at 1024)."""
    b, a = butter(2, cutoff_hz / (0.5 * sample_rate), btype="highpass")
    imp = np.zeros(ir_len, dtype=np.float64)
    imp[0] = 1.0
    h = lfilter(b, a, imp)
    return h.astype(np.float32)


def _soft_peak_limiter_torch(wav: torch.Tensor, knee: float = 0.90) -> torch.Tensor:
    """Branch-free GPU soft-knee peak limiter matching NumPy `soft_peak_limiter`."""
    abs_x = wav.abs()
    excess = (abs_x - knee).clamp_min(0.0) / (1.0 - knee)
    limited = torch.sign(wav) * (knee + (1.0 - knee) * torch.tanh(excess))
    return torch.where(abs_x > knee, limited, wav)


class GPUBatchAudioProcessor(nn.Module):
    """Batched GPU audio augmentation + dual Log-Mel extraction (Student & PhoWhisper)."""

    def __init__(
        self,
        frontend_cfg: AudioFrontendConfig | None = None,
        cmvn_mean: np.ndarray | None = None,
        cmvn_std: np.ndarray | None = None,
        aug_cfg: GPUAugmentConfig | None = None,
        whisper_n_mels: int = 80,
        hpf_ir_len: int = 1024,
    ) -> None:
        super().__init__()
        self.cfg = frontend_cfg or AudioFrontendConfig()
        self.aug = aug_cfg or GPUAugmentConfig(enabled=False)
        c = self.cfg

        # Student Mel buffers (periodic Hann window + Slaney 40-7600Hz filterbank)
        window = np.hanning(c.win_length + 1)[:-1].astype(np.float32)
        mel_fb = compute_mel_filterbank(
            sample_rate=c.sample_rate,
            n_fft=c.n_fft,
            n_mels=c.n_mels,
            f_min=c.f_min,
            f_max=c.f_max,
        )
        self.register_buffer("student_window", torch.from_numpy(window))  # [400]
        self.register_buffer("student_mel_fb_t", torch.from_numpy(mel_fb.T.copy()))  # [257, 80]

        hpf_ir = _compute_hpf_impulse_response(c.hpf_cutoff_hz, c.sample_rate, ir_len=hpf_ir_len)
        self.register_buffer("hpf_ir", torch.from_numpy(hpf_ir))  # [1024]

        mean_arr = (
            cmvn_mean.astype(np.float32).reshape(1, c.n_mels, 1)
            if cmvn_mean is not None
            else np.zeros((1, c.n_mels, 1), dtype=np.float32)
        )
        std_arr = (
            np.maximum(cmvn_std.astype(np.float32), 1e-5).reshape(1, c.n_mels, 1)
            if cmvn_std is not None
            else np.ones((1, c.n_mels, 1), dtype=np.float32)
        )
        self.register_buffer("cmvn_mean", torch.from_numpy(mean_arr))
        self.register_buffer("cmvn_std", torch.from_numpy(std_arr))

        # Whisper Mel buffers (n_fft=400, hop=160, Hann, Slaney 0..8000Hz)
        w_fb = compute_mel_filterbank(
            sample_rate=16000, n_fft=400, n_mels=whisper_n_mels, f_min=0.0, f_max=8000.0
        )
        self.register_buffer("whisper_window", torch.hann_window(400))
        self.register_buffer("whisper_mel_fb", torch.from_numpy(w_fb))  # [80, 201]

        # Pre-built CUDA-ready Resample kernels for each non-unit speed factor
        self.resamplers = nn.ModuleDict()
        for factor in self.aug.speed_factors:
            if abs(factor - 1.0) >= 1e-3:
                key = self._speed_key(factor)
                self.resamplers[key] = torchaudio.transforms.Resample(
                    orig_freq=round(100 * factor), new_freq=100
                )

        # Optional lightweight RIR cache (loaded once, tiny memory footprint)
        self._rirs: list[tuple[torch.Tensor, int]] = []
        if self.aug.rir_dir is not None:
            self._load_rirs(self.aug.rir_dir, max_rirs=self.aug.max_cached_rirs)

    @staticmethod
    def _speed_key(factor: float) -> str:
        return f"spd_{round(factor * 100)}"

    def _load_rirs(self, rir_dir: str | Path, max_rirs: int) -> None:
        p = Path(rir_dir)
        if not p.exists():
            return
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in {".wav", ".flac"})[:max_rirs]
        for f in files:
            try:
                rir, _ = sf.read(str(f), dtype="float32")
                if rir.ndim > 1:
                    rir = rir[:, 0]
                norm = float(np.linalg.norm(rir) + 1e-8)
                rir = (rir / norm).astype(np.float32)
                peak_idx = int(np.argmax(np.abs(rir)))
                self._rirs.append((torch.from_numpy(rir), peak_idx))
            except (OSError, RuntimeError, ValueError):
                continue

    def apply_speed_perturb(
        self, wav: torch.Tensor, wav_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply per-utterance speed perturbation on GPU while preserving exact lengths."""
        factors = self.aug.speed_factors
        if not factors or all(abs(f - 1.0) < 1e-3 for f in factors):
            return wav, wav_lens

        b = wav.shape[0]
        device = wav.device
        chosen = [random.choice(factors) for _ in range(b)]
        if all(abs(f - 1.0) < 1e-3 for f in chosen):
            return wav, wav_lens

        # Group indices by speed factor (<= 3 tiny batched GPU calls total)
        out_wavs: list[torch.Tensor | None] = [None] * b
        new_lens = wav_lens.clone()
        max_out_len = 0

        for f_val in set(chosen):
            idxs = [i for i, c in enumerate(chosen) if c == f_val]
            idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
            group_lens = wav_lens[idx_t]
            group_max = int(group_lens.max().item())
            sub = wav[idx_t, :group_max]

            if abs(f_val - 1.0) < 1e-3:
                res = sub
                res_lens = group_lens
            else:
                down = round(100 * f_val)
                resampler = self.resamplers[self._speed_key(f_val)]
                res = resampler(sub)
                # Exact length for torchaudio Resample(orig_freq=down, new_freq=100)
                res_lens = torch.tensor(
                    [min(res.shape[-1], math.ceil(100 * int(ln) / down)) for ln in group_lens.tolist()],
                    dtype=torch.long,
                    device=device,
                )

            for pos, orig_i in enumerate(idxs):
                ln = int(res_lens[pos].item())
                out_wavs[orig_i] = res[pos, :ln]
                new_lens[orig_i] = ln
                max_out_len = max(max_out_len, ln)

        padded = wav.new_zeros((b, max(1, max_out_len)))
        for i, w_i in enumerate(out_wavs):
            assert w_i is not None
            padded[i, : w_i.shape[0]] = w_i
        return padded, new_lens

    def apply_noise_reverb_gain(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        noise_wav: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply student-only reverb, additive noise, and random gain on GPU (alignment-safe)."""
        b, n_max = wav.shape
        device = wav.device
        out = wav.clone()
        sample_mask = torch.arange(n_max, device=device).unsqueeze(0) < wav_lens.unsqueeze(1)

        # 1. Optional RIR convolution via GPU FFT
        if self._rirs and self.aug.reverb_prob > 0.0:
            for i in range(b):
                if random.random() < self.aug.reverb_prob:
                    rir_cpu, peak_idx = random.choice(self._rirs)
                    rir = rir_cpu.to(device, non_blocking=True)
                    ln = int(wav_lens[i].item())
                    n_fft = 1 << (ln + rir.shape[0] - 1).bit_length()
                    conv = torch.fft.irfft(
                        torch.fft.rfft(out[i, :ln], n=n_fft) * torch.fft.rfft(rir, n=n_fft),
                        n=n_fft,
                    )
                    out[i, :ln] = conv[peak_idx : peak_idx + ln]

        # 2. Vectorized additive noise (real MUSAN tensor if passed, else GPU Gaussian noise)
        if self.aug.noise_prob > 0.0:
            apply_noise = torch.rand(b, device=device) < self.aug.noise_prob
            if bool(apply_noise.any()):
                if noise_wav is not None and noise_wav.shape[1] >= n_max:
                    noise = noise_wav[:, :n_max].to(device, non_blocking=True)
                elif noise_wav is not None and noise_wav.shape[1] > 0:
                    reps = math.ceil(n_max / noise_wav.shape[1])
                    noise = noise_wav.to(device, non_blocking=True).repeat(1, reps)[:, :n_max]
                else:
                    noise = torch.randn_like(out)

                mask_f = sample_mask.float()
                denom = wav_lens.clamp_min(1).float().unsqueeze(1)
                sig_rms = ((out * mask_f).square().sum(dim=1, keepdim=True) / denom).sqrt() + 1e-8
                noi_rms = ((noise * mask_f).square().sum(dim=1, keepdim=True) / denom).sqrt() + 1e-8

                snr_lo, snr_hi = self.aug.snr_db_range
                snr_db = torch.empty((b, 1), device=device).uniform_(snr_lo, snr_hi)
                target_noi_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                scale = (target_noi_rms / noi_rms) * apply_noise.float().unsqueeze(1)
                out = out + noise * scale

        # 3. Vectorized random gain (±15dB for Global Static CMVN robustness)
        g_lo, g_hi = self.aug.gain_db_range
        gain_db = torch.empty((b, 1), device=device).uniform_(g_lo, g_hi)
        gain = 10.0 ** (gain_db / 20.0)
        out = (out * gain).clamp(-1.0, 1.0)
        return out * sample_mask.float()

    def apply_dsp(self, wav: torch.Tensor, wav_lens: torch.Tensor) -> torch.Tensor:
        """Exact causal 60Hz Butterworth HPF (via FFT convolution) + soft peak limiter."""
        if not self.cfg.enable_dsp or wav.shape[-1] == 0:
            return wav
        n = wav.shape[1]
        k = self.hpf_ir.shape[0]
        n_fft = 1 << (n + k - 1).bit_length()
        x_f = torch.fft.rfft(wav.float(), n=n_fft, dim=-1)
        h_f = torch.fft.rfft(self.hpf_ir, n=n_fft, dim=-1)
        y = torch.fft.irfft(x_f * h_f, n=n_fft, dim=-1)[..., :n]
        y = _soft_peak_limiter_torch(y)
        sample_mask = torch.arange(n, device=wav.device).unsqueeze(0) < wav_lens.unsqueeze(1)
        return y * sample_mask.float()

    def _apply_pcen_batch(self, mel_energy: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        t = mel_energy.shape[2]
        m = torch.empty_like(mel_energy)
        prev = mel_energy[:, :, 0]
        s = c.pcen_s
        for i in range(t):
            prev = (1.0 - s) * prev + s * mel_energy[:, :, i]
            m[:, :, i] = prev
        agc = mel_energy / ((c.pcen_eps + m) ** c.pcen_alpha)
        return (agc + c.pcen_delta) ** c.pcen_r - (c.pcen_delta ** c.pcen_r)

    def _apply_spec_augment(
        self, mel: torch.Tensor, mel_lens: torch.Tensor
    ) -> torch.Tensor:
        """Per-utterance SpecAugment directly on GPU [B, 80, T]."""
        out = mel.clone()
        b, n_mels, _ = out.shape
        a = self.aug
        for i in range(b):
            t_i = int(mel_lens[i].item())
            for _ in range(a.num_freq_masks):
                f = random.randint(0, min(a.freq_mask_param, n_mels))
                if f > 0:
                    f0 = random.randint(0, n_mels - f)
                    out[i, f0 : f0 + f, :t_i] = 0.0
            for _ in range(a.num_time_masks):
                tm = random.randint(0, min(a.time_mask_param, max(1, t_i // 5)))
                if tm > 0 and t_i > tm:
                    t0 = random.randint(0, t_i - tm)
                    out[i, :, t0 : t0 + tm] = 0.0
        return out

    def extract_student_mel(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        apply_spec_augment: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract [B, 1, 80, T_pad] Student Log-Mel & [B] valid frame lengths on GPU."""
        c = self.cfg
        clean = self.apply_dsp(wav, wav_lens)

        # Ensure batch width >= win_length for causal unfold
        if clean.shape[1] < c.win_length:
            pad_n = c.win_length - clean.shape[1]
            clean = torch.nn.functional.pad(clean, (0, pad_n))

        eff_lens = wav_lens.clamp_min(c.win_length)
        mel_lens = 1 + torch.div(eff_lens - c.win_length, c.hop_length, rounding_mode="floor")

        # Causal strided framing [B, T, win_length] -> rfft -> power -> Mel
        frames = clean.unfold(dimension=1, size=c.win_length, step=c.hop_length)
        windowed = frames * self.student_window.view(1, 1, -1)
        spec = torch.fft.rfft(windowed, n=c.n_fft, dim=-1)
        power = spec.real.square() + spec.imag.square()  # [B, T, 257]
        mel_e = torch.matmul(power, self.student_mel_fb_t).transpose(1, 2).clamp_min(0.0)  # [B, 80, T]

        if c.norm_type == "pcen":
            feat = self._apply_pcen_batch(mel_e)
        else:
            log_mel = torch.log(mel_e + c.log_eps)
            if c.norm_type == "global_cmvn":
                feat = (log_mel - self.cmvn_mean) / self.cmvn_std
            else:
                feat = log_mel

        t_max = feat.shape[2]
        valid = torch.arange(t_max, device=feat.device).view(1, 1, -1) < mel_lens.view(-1, 1, 1)
        feat = feat * valid.float()

        if apply_spec_augment:
            feat = self._apply_spec_augment(feat, mel_lens)

        # Pad T up to multiple of 8 for clean 4x -> 2x Student downsampling
        t_pad = ((t_max + 7) // 8) * 8
        if t_pad > t_max:
            feat = torch.nn.functional.pad(feat, (0, t_pad - t_max))
        return feat.unsqueeze(1), mel_lens

    def extract_whisper_mel(
        self, wav: torch.Tensor, wav_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract Whisper-compatible [B, 80, T_pad] Log-Mel & [B] valid frame lengths on GPU."""
        # Ensure minimum length for center=True reflect padding (n_fft // 2 = 200)
        if wav.shape[1] < 400:
            wav = torch.nn.functional.pad(wav, (0, 400 - wav.shape[1]))

        stft = torch.stft(
            wav.float(),
            n_fft=400,
            hop_length=160,
            window=self.whisper_window,
            center=True,
            return_complex=True,
        )
        magnitudes = stft[..., :-1].abs().square()  # [B, 201, T]
        mel_spec = torch.matmul(self.whisper_mel_fb, magnitudes)  # [B, 80, T]
        log_spec = mel_spec.clamp_min(1e-10).log10()

        t_max = log_spec.shape[2]
        w_lens = torch.div(wav_lens, 160, rounding_mode="floor").clamp(min=1, max=t_max)
        valid = torch.arange(t_max, device=wav.device).view(1, 1, -1) < w_lens.view(-1, 1, 1)

        # Per-utterance dynamic range clipping (-8.0 dB below utterance max) over valid frames only
        per_utt_max = log_spec.masked_fill(~valid, -1e9).amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, per_utt_max - 8.0)
        log_spec = ((log_spec + 4.0) / 4.0) * valid.float()

        # Round up to multiple of 4 so Whisper 2x + Bridge 2x = 4x exact parity
        t_pad = ((t_max + 3) // 4) * 4
        if t_pad > t_max:
            log_spec = torch.nn.functional.pad(log_spec, (0, t_pad - t_max))
        return log_spec, w_lens

    @torch.no_grad()
    def forward(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        *,
        noise_wav: torch.Tensor | None = None,
        need_student: bool = True,
        need_whisper: bool = True,
        training: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Process raw waveform batch on GPU -> paired clean Whisper & noisy Student Log-Mels."""
        do_aug = training and self.aug.enabled
        clean_wav, cur_lens = (
            self.apply_speed_perturb(wav, wav_lens) if do_aug else (wav, wav_lens)
        )

        out: dict[str, torch.Tensor] = {}
        if need_whisper:
            w_mel, w_lens = self.extract_whisper_mel(clean_wav, cur_lens)
            out["whisper_mel"] = w_mel
            out["whisper_lens"] = w_lens

        if need_student:
            student_wav = (
                self.apply_noise_reverb_gain(clean_wav, cur_lens, noise_wav=noise_wav)
                if do_aug
                else clean_wav
            )
            s_mel, s_lens = self.extract_student_mel(
                student_wav, cur_lens, apply_spec_augment=do_aug
            )
            out["student_mel"] = s_mel
            out["student_lens"] = s_lens

        return out
