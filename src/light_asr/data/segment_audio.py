"""VAD Pre-Segmentation for 800-900h raw unlabeled Vietnamese audio.

Cuts arbitrary-length audio files (.wav, .flac, .mp3, .m4a) into clean 1.5s-15.0s
16kHz mono PCM16 utterances with 150ms boundary padding, ready for PhoWhisper-large
pseudo-labeling and dynamic length-bucketed CTC/KD training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from light_asr.data.manifest import ManifestEntry, write_manifest


@dataclass
class SegmentConfig:
    sample_rate: int = 16000
    min_duration_sec: float = 1.5
    max_duration_sec: float = 15.0
    pad_sec: float = 0.15
    frame_ms: int = 20
    energy_db_threshold: float = -38.0
    min_silence_sec: float = 0.35


def load_audio_16k_mono(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load audio file as float32 mono at target_sr (uses soundfile, falls back to torchaudio)."""
    p = Path(path)
    try:
        wav, sr = sf.read(str(p), dtype="float32")
    except Exception:
        import torchaudio

        t_wav, sr = torchaudio.load(str(p))
        wav = t_wav.mean(dim=0).numpy().astype(np.float32)

    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        wav = resample_poly(wav, target_sr // gcd, sr // gcd).astype(np.float32)
    return np.clip(wav, -1.0, 1.0)


def detect_speech_segments(wav: np.ndarray, cfg: SegmentConfig) -> list[tuple[int, int]]:
    """Fast adaptive energy+ZCR VAD splitting audio into [min_dur, max_dur] sample spans."""
    sr = cfg.sample_rate
    frame_len = int(sr * cfg.frame_ms / 1000)
    n_frames = len(wav) // frame_len
    if n_frames == 0:
        return []

    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    db = 20.0 * np.log10(rms + 1e-10)

    # Adaptive threshold relative to 20th-percentile noise floor
    noise_floor = float(np.percentile(db, 20))
    thresh = max(cfg.energy_db_threshold, noise_floor + 10.0)
    speech = db > thresh

    min_sil_frames = max(1, int(cfg.min_silence_sec * 1000 / cfg.frame_ms))
    pad_samples = int(cfg.pad_sec * sr)
    min_samples = int(cfg.min_duration_sec * sr)
    max_samples = int(cfg.max_duration_sec * sr)

    # Merge short silence gaps < min_silence_sec
    raw_spans: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    sil_run = 0
    for i, is_sp in enumerate(speech):
        if is_sp:
            if not in_seg:
                in_seg = True
                start = i
            sil_run = 0
        elif in_seg:
            sil_run += 1
            if sil_run >= min_sil_frames:
                raw_spans.append((start * frame_len, (i - sil_run + 1) * frame_len))
                in_seg = False
                sil_run = 0
    if in_seg:
        raw_spans.append((start * frame_len, n_frames * frame_len))

    # Apply padding, split overly long segments at lowest-energy valley inside [min, max]
    final_spans: list[tuple[int, int]] = []
    for s0, e0 in raw_spans:
        s = max(0, s0 - pad_samples)
        e = min(len(wav), e0 + pad_samples)
        while (e - s) > max_samples:
            # Find quietest frame in [s + 0.6*max, s + max]
            search_lo = (s + int(0.6 * max_samples)) // frame_len
            search_hi = min(n_frames - 1, (s + max_samples) // frame_len)
            cut_frame = search_lo + int(np.argmin(rms[search_lo : search_hi + 1]))
            cut = min(e, max(s + min_samples, cut_frame * frame_len))
            if (cut - s) >= min_samples:
                final_spans.append((s, cut))
            s = max(0, cut - pad_samples)
        if (e - s) >= min_samples:
            final_spans.append((s, e))
    return final_spans


def segment_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    manifest_out: str | Path,
    cfg: SegmentConfig | None = None,
) -> list[ManifestEntry]:
    """Segment all raw audio files under input_dir into clean 16kHz PCM16 .wav clips."""
    cfg = cfg or SegmentConfig()
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    audio_files = sorted(p for p in in_root.rglob("*") if p.suffix.lower() in exts)

    entries: list[ManifestEntry] = []
    seg_idx = 0
    for src in audio_files:
        wav = load_audio_16k_mono(src, target_sr=cfg.sample_rate)
        spans = detect_speech_segments(wav, cfg)
        for s, e in spans:
            clip = wav[s:e]
            shard = f"shard_{seg_idx // 5000:04d}"
            clip_path = out_root / shard / f"utt_{seg_idx:08d}.wav"
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(clip_path), clip, cfg.sample_rate, subtype="PCM_16")
            entries.append(
                ManifestEntry(
                    audio_path=str(clip_path.resolve()),
                    duration=round(len(clip) / cfg.sample_rate, 3),
                    start_sec=round(s / cfg.sample_rate, 3),
                    end_sec=round(e / cfg.sample_rate, 3),
                )
            )
            seg_idx += 1

    write_manifest(entries, manifest_out)
    return entries
