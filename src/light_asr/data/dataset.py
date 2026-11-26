"""Clean-Teacher / Noisy-Student Paired Dataset & Dynamic Length Bucketing Sampler."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from light_asr.audio.augment import AudioAugmenter, SpecAugment
from light_asr.audio.frontend import StreamingAudioFrontend
from light_asr.data.manifest import ManifestEntry
from light_asr.data.segment_audio import load_audio_16k_mono
from light_asr.data.tokenizer import VietnameseBPETokenizer


def compute_whisper_log_mel(wav: np.ndarray, n_mels: int = 80) -> np.ndarray:
    """Whisper-compatible 80-dim Log-Mel [80, T] (n_fft=400, hop=160, Hann, Slaney, log10 scale)."""
    # Use torch STFT for speed & exact OpenAI Whisper parity
    t_wav = torch.from_numpy(wav).float()
    window = torch.hann_window(400)
    stft = torch.stft(t_wav, n_fft=400, hop_length=160, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2  # [201, T]

    # Build Mel filterbank matching Whisper (0..8000 Hz, Slaney)
    from light_asr.audio.frontend import compute_mel_filterbank

    fb = torch.from_numpy(
        compute_mel_filterbank(sample_rate=16000, n_fft=400, n_mels=n_mels, f_min=0.0, f_max=8000.0)
    )
    mel_spec = fb @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.numpy().astype(np.float32)


class PairedCleanNoisyDataset(Dataset):
    """Yields paired clean (for PhoWhisper-large) and noisy/augmented (for Student) features."""

    def __init__(
        self,
        entries: list[ManifestEntry],
        tokenizer: VietnameseBPETokenizer,
        frontend: StreamingAudioFrontend,
        augmenter: AudioAugmenter | None = None,
        spec_augment: SpecAugment | None = None,
        return_whisper_mel: bool = True,
        max_duration_sec: float = 15.0,
    ) -> None:
        self.entries = [e for e in entries if 0.3 <= e.duration <= max_duration_sec]
        self.tokenizer = tokenizer
        self.frontend = frontend
        self.augmenter = augmenter
        self.spec_augment = spec_augment
        self.return_whisper_mel = return_whisper_mel

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.entries[idx]
        wav = load_audio_16k_mono(entry.audio_path, target_sr=self.frontend.cfg.sample_rate)

        # Optional speed perturbation applied identically to BOTH teacher & student to keep alignment
        if self.augmenter is not None:
            wav, _ = self.augmenter.apply_speed_perturb(wav)

        # Student waveform receives noise/reverb/gain corruptions; Teacher stays clean
        student_wav = (
            self.augmenter.apply_noise_and_reverb(wav) if self.augmenter is not None else wav
        )
        student_mel = torch.from_numpy(self.frontend(student_wav))  # [80, T]
        if self.spec_augment is not None:
            student_mel = self.spec_augment(student_mel)

        tokens = torch.tensor(self.tokenizer.encode(entry.text), dtype=torch.long)
        item: dict[str, Any] = {
            "student_mel": student_mel,  # [80, T_s]
            "tokens": tokens,
            "confidence": float(entry.confidence),
            "topk_path": entry.topk_path,
        }
        if self.return_whisper_mel:
            item["whisper_mel"] = torch.from_numpy(compute_whisper_log_mel(wav))  # [80, T_w]
        return item


def collate_paired_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    b = len(batch)
    max_s = max(x["student_mel"].shape[1] for x in batch)
    # Round up to multiple of 8 for clean 4x -> 2x downsampling
    max_s = ((max_s + 7) // 8) * 8

    student_mels = torch.zeros(b, 1, 80, max_s, dtype=torch.float32)
    student_lens = torch.zeros(b, dtype=torch.long)
    token_list = []
    token_lens = torch.zeros(b, dtype=torch.long)
    confidences = torch.zeros(b, dtype=torch.float32)

    for i, item in enumerate(batch):
        ts = item["student_mel"].shape[1]
        student_mels[i, 0, :, :ts] = item["student_mel"]
        student_lens[i] = ts
        token_list.append(item["tokens"])
        token_lens[i] = len(item["tokens"])
        confidences[i] = item["confidence"]

    out: dict[str, Any] = {
        "student_mel": student_mels,
        "student_lens": student_lens,
        "tokens": torch.cat(token_list, dim=0) if sum(token_lens.tolist()) > 0 else torch.zeros(0, dtype=torch.long),
        "token_lens": token_lens,
        "confidences": confidences,
    }

    if "whisper_mel" in batch[0]:
        max_w = max(x["whisper_mel"].shape[1] for x in batch)
        # Round up to multiple of 4 so Whisper 2x + Bridge 2x = 4x exact parity
        max_w = ((max_w + 3) // 4) * 4
        w_mels = torch.zeros(b, 80, max_w, dtype=torch.float32)
        w_lens = torch.zeros(b, dtype=torch.long)
        for i, item in enumerate(batch):
            tw = item["whisper_mel"].shape[1]
            w_mels[i, :, :tw] = item["whisper_mel"]
            w_lens[i] = tw
        out["whisper_mel"] = w_mels
        out["whisper_lens"] = w_lens

    return out


def worker_init_low_cpu(_worker_id: int) -> None:
    """Prevent each DataLoader worker from spawning 12+ OpenBLAS/OMP threads."""
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


class RawWaveformDataset(Dataset):
    """Ultra-lightweight CPU dataset that performs ONLY disk I/O + BPE tokenization.

    All DSP, Speed Perturb, Noise/RIR/Gain, Log-Mel, and SpecAugment run in batched
    form on GPU via `GPUBatchAudioProcessor`, keeping CPU usage minimal (<10%).
    """

    def __init__(
        self,
        entries: list[ManifestEntry],
        tokenizer: VietnameseBPETokenizer,
        sample_rate: int = 16000,
        max_duration_sec: float = 15.0,
        noise_dir: str | None = None,
    ) -> None:
        from pathlib import Path

        self.entries = [e for e in entries if 0.3 <= e.duration <= max_duration_sec]
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.noise_files: list[Path] = []
        if noise_dir is not None:
            p = Path(noise_dir)
            if p.exists():
                self.noise_files = [
                    f for f in p.rglob("*") if f.suffix.lower() in {".wav", ".flac"}
                ]

    def __len__(self) -> int:
        return len(self.entries)

    def _read_random_noise(self, target_len: int) -> np.ndarray:
        import soundfile as sf

        nf = random.choice(self.noise_files)
        with sf.SoundFile(str(nf)) as f:
            total = len(f)
            if total > target_len:
                f.seek(random.randint(0, total - target_len))
                arr = f.read(target_len, dtype="float32")
            else:
                arr = f.read(dtype="float32")
        if arr.ndim > 1:
            arr = arr[:, 0]
        if arr.size < target_len:
            reps = int(np.ceil(target_len / max(1, arr.size)))
            arr = np.tile(arr, reps)[:target_len]
        return arr.astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.entries[idx]
        wav = load_audio_16k_mono(entry.audio_path, target_sr=self.sample_rate)
        tokens = torch.tensor(self.tokenizer.encode(entry.text), dtype=torch.long)
        item: dict[str, Any] = {
            "wav": torch.from_numpy(wav),
            "tokens": tokens,
            "confidence": float(entry.confidence),
        }
        if self.noise_files:
            item["noise_wav"] = torch.from_numpy(self._read_random_noise(len(wav)))
        return item


def collate_raw_waveforms(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad raw 16kHz waveforms into a single contiguous [B, N_max] tensor for GPU upload."""
    b = len(batch)
    max_n = max(int(x["wav"].shape[0]) for x in batch)
    wavs = torch.zeros(b, max_n, dtype=torch.float32)
    wav_lens = torch.zeros(b, dtype=torch.long)
    token_list = []
    token_lens = torch.zeros(b, dtype=torch.long)
    confidences = torch.zeros(b, dtype=torch.float32)

    for i, item in enumerate(batch):
        n = int(item["wav"].shape[0])
        wavs[i, :n] = item["wav"]
        wav_lens[i] = n
        token_list.append(item["tokens"])
        token_lens[i] = len(item["tokens"])
        confidences[i] = item["confidence"]

    out: dict[str, Any] = {
        "wav": wavs,
        "wav_lens": wav_lens,
        "tokens": torch.cat(token_list, dim=0)
        if sum(token_lens.tolist()) > 0
        else torch.zeros(0, dtype=torch.long),
        "token_lens": token_lens,
        "confidences": confidences,
    }
    if "noise_wav" in batch[0]:
        noises = torch.zeros(b, max_n, dtype=torch.float32)
        for i, item in enumerate(batch):
            nw = item["noise_wav"]
            n = min(max_n, int(nw.shape[0]))
            noises[i, :n] = nw[:n]
        out["noise_wav"] = noises
    return out


class DynamicBucketBatchSampler(Sampler[list[int]]):
    """Groups utterances of similar duration so each batch fits VRAM with minimal padding."""

    def __init__(
        self,
        durations: list[float],
        max_batch_seconds: float = 180.0,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.durations = durations
        self.max_batch_seconds = max_batch_seconds
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        indices = sorted(range(len(self.durations)), key=lambda i: self.durations[i])
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0.0
        for idx in indices:
            d = max(0.5, self.durations[idx])
            new_max = max(cur_max, d)
            if cur and new_max * (len(cur) + 1) > self.max_batch_seconds:
                batches.append(cur)
                cur = [idx]
                cur_max = d
            else:
                cur.append(idx)
                cur_max = new_max
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        total = sum(max(0.5, d) for d in self.durations)
        return max(1, int(total / self.max_batch_seconds))
