"""Phase 2B: Train ~3.5M CTC Bridge Head on top of Frozen vinai/PhoWhisper-large Encoder."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jiwer
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from light_asr.audio.frontend import AudioFrontendConfig
from light_asr.audio.gpu_frontend import GPUAugmentConfig, GPUBatchAudioProcessor
from light_asr.data.dataset import (
    DynamicBucketBatchSampler,
    RawWaveformDataset,
    collate_raw_waveforms,
    worker_init_low_cpu,
)
from light_asr.data.manifest import read_manifest
from light_asr.data.tokenizer import VietnameseBPETokenizer, normalize_vietnamese_text
from light_asr.distill.phowhisper_teacher import PhoWhisperLargeCTCTeacher


def _greedy_ctc_decode(logits_btv: torch.Tensor, lens: torch.Tensor, tok: VietnameseBPETokenizer) -> list[str]:
    preds = logits_btv.argmax(dim=-1).cpu().tolist()
    out = []
    for seq, length in zip(preds, lens.tolist()):
        collapsed = []
        prev = -1
        for idx in seq[: int(length)]:
            if idx != 0 and idx != prev:
                collapsed.append(idx)
            prev = idx
        out.append(tok.decode(collapsed))
    return out


@torch.no_grad()
def evaluate_bridge_wer(
    teacher: PhoWhisperLargeCTCTeacher,
    gpu_proc: GPUBatchAudioProcessor,
    val_loader: DataLoader,
    tok: VietnameseBPETokenizer,
    device: str,
) -> float:
    teacher.bridge.eval()
    refs, hyps = [], []
    for batch in val_loader:
        wav = batch["wav"].to(device, non_blocking=True)
        wav_lens = batch["wav_lens"].to(device, non_blocking=True)
        feats = gpu_proc(wav, wav_lens, need_student=False, need_whisper=True, training=False)
        w_mel = feats["whisper_mel"]
        w_lens = torch.div(feats["whisper_lens"], 4, rounding_mode="floor")
        out = teacher(w_mel, return_features=False)
        logits = out["logits"]
        w_lens = w_lens.clamp(max=logits.shape[1])
        hyps.extend(_greedy_ctc_decode(logits, w_lens, tok))

        # Reconstruct reference text from token ids
        offset = 0
        flat_toks = batch["tokens"].tolist()
        for tl in batch["token_lens"].tolist():
            refs.append(normalize_vietnamese_text(tok.decode(flat_toks[offset : offset + tl])))
            offset += tl
    return float(jiwer.wer(refs, hyps) * 100.0) if refs else 100.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--config", default="configs/distill_phowhisper.yaml")
    ap.add_argument("--out-ckpt", default="checkpoints/phowhisper_large_ctc_bridge.pt")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-max-seconds", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    t_cfg = cfg["teacher"]
    b_cfg = cfg["bridge"]
    num_epochs = int(args.epochs or b_cfg["epochs"])
    batch_max_sec = float(args.batch_max_seconds or b_cfg["batch_max_seconds"])

    tok = VietnameseBPETokenizer(args.tokenizer)
    entries = read_manifest(args.train_manifest)
    fe_cfg = AudioFrontendConfig()
    gpu_proc = GPUBatchAudioProcessor(
        frontend_cfg=fe_cfg,
        aug_cfg=GPUAugmentConfig(enabled=False),
    ).to(args.device)

    ds = RawWaveformDataset(
        entries,
        tokenizer=tok,
        sample_rate=fe_cfg.sample_rate,
        max_duration_sec=float(t_cfg["max_audio_sec"]),
    )
    sampler = DynamicBucketBatchSampler(
        [e.duration for e in ds.entries], max_batch_seconds=batch_max_sec
    )
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=False,
        worker_init_fn=worker_init_low_cpu,
        collate_fn=collate_raw_waveforms,
    )

    val_loader = None
    if args.val_manifest:
        val_entries = read_manifest(args.val_manifest)
        val_ds = RawWaveformDataset(
            val_entries,
            tokenizer=tok,
            sample_rate=fe_cfg.sample_rate,
            max_duration_sec=float(t_cfg["max_audio_sec"]),
        )
        val_sampler = DynamicBucketBatchSampler(
            [e.duration for e in val_ds.entries], max_batch_seconds=batch_max_sec, shuffle=False
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=min(2, args.num_workers),
            pin_memory=False,
            persistent_workers=False,
            worker_init_fn=worker_init_low_cpu,
            collate_fn=collate_raw_waveforms,
        )

    teacher = PhoWhisperLargeCTCTeacher(
        model_id=t_cfg["model_id"],
        vocab_size=tok.vocab_size,
        bridge_dim=int(b_cfg["hidden_dim"]),
        num_bridge_blocks=int(b_cfg["num_adapter_blocks"]),
        feature_layers=tuple(t_cfg["feature_layers"]),
        dynamic_length_bucketing=bool(t_cfg["dynamic_length_bucketing"]),
    ).to(args.device)

    optimizer = torch.optim.AdamW(
        teacher.bridge.parameters(),
        lr=float(b_cfg["lr"]),
        weight_decay=float(b_cfg["weight_decay"]),
    )
    total_steps = max(1, len(sampler) * num_epochs)
    warmup = min(int(b_cfg.get("warmup_steps", 500)), max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ctc_fn = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    best_wer = 999.0

    for epoch in range(1, num_epochs + 1):
        sampler.set_epoch(epoch)
        teacher.bridge.train()
        total_loss = 0.0
        steps = 0
        for batch in tqdm(loader, desc=f"Bridge Epoch {epoch}/{num_epochs}"):
            wav = batch["wav"].to(args.device, non_blocking=True)
            wav_lens = batch["wav_lens"].to(args.device, non_blocking=True)
            targets = batch["tokens"].to(args.device, non_blocking=True)
            t_lens = batch["token_lens"].to(args.device, non_blocking=True)
            confs = batch["confidences"].to(args.device, non_blocking=True)

            feats = gpu_proc(wav, wav_lens, need_student=False, need_whisper=True, training=False)
            w_mel = feats["whisper_mel"]
            w_lens = torch.div(feats["whisper_lens"], 4, rounding_mode="floor")

            out = teacher(w_mel, return_features=False)
            logits = out["logits"]
            w_lens = w_lens.clamp(max=logits.shape[1])
            log_probs = F.log_softmax(logits.float().transpose(0, 1), dim=-1)
            per_utt = ctc_fn(log_probs, targets, w_lens, t_lens) / t_lens.clamp(min=1).float()
            loss = (per_utt * confs).sum() / confs.sum().clamp(min=1e-6)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.bridge.parameters(), float(b_cfg["grad_clip"]))
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            steps += 1

        vram_gb = (
            torch.cuda.max_memory_allocated() / 1e9 if args.device.startswith("cuda") else 0.0
        )
        msg = (
            f"Epoch {epoch}/{num_epochs}: bridge_ctc_loss = {total_loss / max(1, steps):.4f} "
            f"| peak_vram = {vram_gb:.2f} GB"
        )
        if val_loader is not None:
            val_wer = evaluate_bridge_wer(teacher, gpu_proc, val_loader, tok, args.device)
            msg += f" | val_greedy_WER = {val_wer:.2f}%"
            if val_wer <= best_wer:
                best_wer = val_wer
                teacher.save_bridge(Path(args.out_ckpt))
        else:
            teacher.save_bridge(Path(args.out_ckpt))
        print(msg, flush=True)


if __name__ == "__main__":
    main()
