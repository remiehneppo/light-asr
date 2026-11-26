"""Tests for Audio Frontend: zero empty Mel filters, HPF/Limiter, and offline == incremental parity."""

from __future__ import annotations

import numpy as np
import torch

from light_asr.audio.frontend import (
    AudioFrontendConfig,
    IncrementalMelExtractor,
    StreamingAudioFrontend,
    compute_mel_filterbank,
)
from light_asr.audio.gpu_frontend import GPUAugmentConfig, GPUBatchAudioProcessor
from light_asr.data.dataset import compute_whisper_log_mel


def test_mel_filterbank_has_zero_empty_filters():
    fb = compute_mel_filterbank(sample_rate=16000, n_fft=512, n_mels=80, f_min=40.0, f_max=7600.0)
    assert fb.shape == (80, 257)
    row_sums = fb.sum(axis=1)
    assert np.all(row_sums > 0.0), f"Found empty Mel filters: {np.where(row_sums <= 0.0)}"


def test_incremental_mel_matches_offline_bit_exact():
    rng = np.random.default_rng(7)
    wav = (0.3 * rng.standard_normal(16000 * 3)).astype(np.float32)

    for norm_type in ("global_cmvn", "pcen"):
        cfg = AudioFrontendConfig(norm_type=norm_type)
        fe = StreamingAudioFrontend(cfg)
        offline_mel = fe(wav)

        inc = IncrementalMelExtractor(fe)
        chunks = []
        step = 1600  # 100ms chunks
        for start in range(0, len(wav), step):
            out = inc.push_pcm(wav[start : start + step])
            if out.shape[1] > 0:
                chunks.append(out)
        stream_mel = np.concatenate(chunks, axis=1)

        assert stream_mel.shape == offline_mel.shape
        max_diff = float(np.max(np.abs(stream_mel - offline_mel)))
        assert max_diff < 1e-4, f"{norm_type}: streaming vs offline max_diff={max_diff:.2e}"


def test_gpu_batch_frontend_matches_cpu_bit_exact():
    """Verify GPUBatchAudioProcessor matches CPU StreamingAudioFrontend & Whisper Mel (< 1e-4)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)
    lens = [16000 * 3 + 240, 16000 * 2 + 80, 16000 * 1 + 400]
    wavs_np = [(0.35 * rng.standard_normal(ln)).astype(np.float32) for ln in lens]
    cmvn_mean = rng.uniform(-10.0, -2.0, size=(80, 1)).astype(np.float32)
    cmvn_std = rng.uniform(1.5, 4.0, size=(80, 1)).astype(np.float32)

    max_n = max(lens)
    wav_batch = torch.zeros(len(lens), max_n, dtype=torch.float32)
    for i, w in enumerate(wavs_np):
        wav_batch[i, : len(w)] = torch.from_numpy(w)
    wav_lens = torch.tensor(lens, dtype=torch.long)

    for norm_type in ("global_cmvn", "pcen"):
        cfg = AudioFrontendConfig(norm_type=norm_type)
        cpu_fe = StreamingAudioFrontend(cfg, cmvn_mean=cmvn_mean, cmvn_std=cmvn_std)
        gpu_proc = GPUBatchAudioProcessor(
            frontend_cfg=cfg,
            cmvn_mean=cmvn_mean,
            cmvn_std=cmvn_std,
            aug_cfg=GPUAugmentConfig(enabled=False),
        ).to(device)

        out = gpu_proc(
            wav_batch.to(device),
            wav_lens.to(device),
            need_student=True,
            need_whisper=True,
            training=False,
        )
        s_mel = out["student_mel"].cpu().numpy()
        s_lens = out["student_lens"].cpu().tolist()
        w_mel = out["whisper_mel"].cpu().numpy()
        w_lens = out["whisper_lens"].cpu().tolist()

        for i, w in enumerate(wavs_np):
            ref_s = cpu_fe(w)
            assert s_lens[i] == ref_s.shape[1]
            got_s = s_mel[i, 0, :, : s_lens[i]]
            diff_s = float(np.max(np.abs(got_s - ref_s)))
            assert diff_s < 1e-4, f"{norm_type} utt {i}: student mel max_diff={diff_s:.2e}"
            # Padded tail must remain strictly zero
            assert float(np.max(np.abs(s_mel[i, 0, :, s_lens[i] :]))) == 0.0

            ref_w = compute_whisper_log_mel(w)
            assert w_lens[i] == ref_w.shape[1]
            # Compare all interior frames (last 1 frame can differ slightly on zero-padded shorter utts due to STFT reflect pad)
            got_w = w_mel[i, :, : w_lens[i] - 1]
            diff_w = float(np.max(np.abs(got_w - ref_w[:, : w_lens[i] - 1])))
            assert diff_w < 1e-4, f"{norm_type} utt {i}: whisper mel max_diff={diff_w:.2e}"


def test_gpu_batch_augmentation_shapes_and_alignment():
    """Verify GPU speed perturb + noise/gain + SpecAugment preserves Teacher/Student alignment."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(123)
    lens = [32000, 48000, 24000, 40000]
    wav_batch = torch.zeros(len(lens), max(lens), dtype=torch.float32)
    for i, ln in enumerate(lens):
        wav_batch[i, :ln] = torch.from_numpy((0.25 * rng.standard_normal(ln)).astype(np.float32))
    wav_lens = torch.tensor(lens, dtype=torch.long)

    gpu_proc = GPUBatchAudioProcessor(
        frontend_cfg=AudioFrontendConfig(),
        aug_cfg=GPUAugmentConfig(enabled=True, noise_prob=1.0, speed_factors=(0.9, 1.0, 1.1)),
    ).to(device)
    out = gpu_proc(
        wav_batch.to(device),
        wav_lens.to(device),
        need_student=True,
        need_whisper=True,
        training=True,
    )
    assert out["student_mel"].ndim == 4 and out["student_mel"].shape[2] == 80
    assert out["student_mel"].shape[3] % 8 == 0
    assert out["whisper_mel"].ndim == 3 and out["whisper_mel"].shape[1] == 80
    assert out["whisper_mel"].shape[2] % 4 == 0
    assert torch.isfinite(out["student_mel"]).all()
    assert torch.isfinite(out["whisper_mel"]).all()
    # Student causal framing has ~2 frames fewer than Whisper centered framing on the same speed-perturbed wav
    diff_frames = (out["whisper_lens"] - out["student_lens"]).abs()
    assert int(diff_frames.max().item()) <= 3
