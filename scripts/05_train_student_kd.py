"""Phase 2C: Clean-Teacher (PhoWhisper-large) / Noisy-Student (8.08M Branchformer) KD Training."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import jiwer
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from light_asr.audio.frontend import AudioFrontendConfig, load_cmvn
from light_asr.audio.gpu_frontend import GPUAugmentConfig, GPUBatchAudioProcessor
from light_asr.data.dataset import (
    DynamicBucketBatchSampler,
    RawWaveformDataset,
    collate_raw_waveforms,
    worker_init_low_cpu,
)
from light_asr.data.manifest import read_manifest
from light_asr.data.tokenizer import VietnameseBPETokenizer, normalize_vietnamese_text
from light_asr.distill.losses import DistillationLoss, DistillLossConfig
from light_asr.distill.phowhisper_teacher import PhoWhisperLargeCTCTeacher
from light_asr.models.encoder import LightASRModel, load_model_config


def update_ema(
    ema_model: torch.nn.Module, model: torch.nn.Module, decay: float, step: int | None = None
) -> None:
    eff_decay = min(decay, (1.0 + step) / (10.0 + step)) if step is not None else decay
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


@torch.no_grad()
def evaluate_student_wer(
    model: LightASRModel,
    gpu_proc: GPUBatchAudioProcessor,
    val_loader: DataLoader,
    tok: VietnameseBPETokenizer,
    device: str,
) -> float:
    model.eval()
    refs, hyps = [], []
    for batch in val_loader:
        wav = batch["wav"].to(device, non_blocking=True)
        wav_lens = batch["wav_lens"].to(device, non_blocking=True)
        feats = gpu_proc(wav, wav_lens, need_student=True, need_whisper=False, training=False)
        s_mel = feats["student_mel"]
        s_lens = feats["student_lens"]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model.forward_offline(s_mel, mel_lengths=s_lens, return_aux=False)
        logits = out["logits"].squeeze(2).transpose(1, 2)  # [B, T25, V]
        preds = logits.argmax(dim=-1).cpu().tolist()
        for seq, length in zip(preds, out["lengths"].tolist()):
            collapsed, prev = [], -1
            for idx in seq[: int(length)]:
                if idx != 0 and idx != prev:
                    collapsed.append(idx)
                prev = idx
            hyps.append(tok.decode(collapsed))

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
    ap.add_argument("--cmvn", default=None, help="Path to cmvn.npz")
    ap.add_argument("--bridge-ckpt", required=True)
    ap.add_argument("--model-config", default="configs/model_branchformer_8m.yaml")
    ap.add_argument("--distill-config", default="configs/distill_phowhisper.yaml")
    ap.add_argument("--noise-dir", default=None)
    ap.add_argument("--rir-dir", default=None)
    ap.add_argument("--out-dir", default="checkpoints/student_fp32_kd")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-max-seconds", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    m_cfg = load_model_config(args.model_config)
    with open(args.distill_config, encoding="utf-8") as f:
        d_raw = yaml.safe_load(f)
    t_cfg, d_cfg, a_cfg = d_raw["teacher"], d_raw["distill"], d_raw["augmentation"]

    tok = VietnameseBPETokenizer(args.tokenizer)
    entries = read_manifest(args.train_manifest)
    cmvn_mean, cmvn_std = load_cmvn(args.cmvn)
    fe_cfg = AudioFrontendConfig()
    spec_cfg = a_cfg["spec_augment"]
    gpu_aug = GPUAugmentConfig(
        enabled=True,
        gain_db_range=tuple(a_cfg["gain_db_range"]),
        noise_prob=float(a_cfg["noise_prob"]),
        snr_db_range=tuple(a_cfg["snr_db_range"]),
        reverb_prob=float(a_cfg["reverb_prob"]),
        speed_factors=tuple(a_cfg["speed_perturb"]),
        freq_mask_param=int(spec_cfg["freq_mask_param"]),
        num_freq_masks=int(spec_cfg["num_freq_masks"]),
        time_mask_param=int(spec_cfg["time_mask_param"]),
        num_time_masks=int(spec_cfg["num_time_masks"]),
        rir_dir=args.rir_dir,
    )
    gpu_proc = GPUBatchAudioProcessor(
        frontend_cfg=fe_cfg,
        cmvn_mean=cmvn_mean,
        cmvn_std=cmvn_std,
        aug_cfg=gpu_aug,
    ).to(args.device)

    batch_max_sec = float(args.batch_max_seconds or d_cfg["batch_max_seconds"])
    ds = RawWaveformDataset(
        entries,
        tokenizer=tok,
        sample_rate=fe_cfg.sample_rate,
        max_duration_sec=float(t_cfg["max_audio_sec"]),
        noise_dir=args.noise_dir,
    )
    sampler = DynamicBucketBatchSampler([e.duration for e in ds.entries], max_batch_seconds=batch_max_sec)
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
        bridge_dim=int(d_raw["bridge"]["hidden_dim"]),
        num_bridge_blocks=int(d_raw["bridge"]["num_adapter_blocks"]),
        feature_layers=tuple(t_cfg["feature_layers"]),
        dynamic_length_bucketing=bool(t_cfg["dynamic_length_bucketing"]),
    ).to(args.device)
    teacher.load_bridge(args.bridge_ckpt, map_location=args.device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = LightASRModel(m_cfg).to(args.device)
    ema_student = copy.deepcopy(student).eval()

    loss_cfg = DistillLossConfig(
        lambda_ctc=float(d_cfg["lambda_ctc"]),
        sc_ctc_weight=float(d_cfg["sc_ctc_weight"]),
        lambda_feat=float(d_cfg["lambda_feat"]),
        lambda_kl=float(d_cfg["lambda_kl"]),
        kl_temperature=float(d_cfg["kl_temperature"]),
        kl_blank_weight=float(d_cfg["kl_blank_weight"]),
        kl_shift_offsets=tuple(d_cfg["kl_shift_offsets"]),
    )
    criterion = DistillationLoss(
        loss_cfg,
        student_feat_dims=[m_cfg.stage2.dim, m_cfg.stage3.dim],
        teacher_dim=teacher.encoder_dim,
    ).to(args.device)

    params = list(student.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=float(d_cfg["lr"]), weight_decay=float(d_cfg["weight_decay"])
    )
    epochs = int(args.epochs or d_cfg["epochs"])
    total_steps = max(1, len(sampler) * epochs)
    warmup = min(int(d_cfg.get("warmup_steps", 1500)), max(1, total_steps // 12))
    min_ratio = float(d_cfg["min_lr"]) / float(d_cfg["lr"])

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_epoch = 1
    best_wer = 999.0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=args.device, weights_only=False)
        student.load_state_dict(ck["model"])
        ema_student.load_state_dict(ck["ema"])
        if "criterion" in ck:
            criterion.load_state_dict(ck["criterion"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        if "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_wer = float(ck.get("best_wer", 999.0))
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_wer={best_wer:.2f}%)")

    use_amp = args.device.startswith("cuda")
    kl_warmup = int(d_cfg.get("kl_warmup_epochs", 2))

    for epoch in range(start_epoch, epochs + 1):
        sampler.set_epoch(epoch)
        student.train()
        kl_scale = min(1.0, epoch / max(1, kl_warmup))
        totals = {"total": 0.0, "ctc": 0.0, "feat": 0.0, "kl": 0.0}
        steps = 0

        for batch in tqdm(loader, desc=f"Student KD Epoch {epoch}/{epochs}"):
            wav = batch["wav"].to(args.device, non_blocking=True)
            wav_lens = batch["wav_lens"].to(args.device, non_blocking=True)
            noise_wav = batch.get("noise_wav")
            targets = batch["tokens"].to(args.device, non_blocking=True)
            t_lens = batch["token_lens"].to(args.device, non_blocking=True)
            confs = batch["confidences"].to(args.device, non_blocking=True)

            feats = gpu_proc(
                wav,
                wav_lens,
                noise_wav=noise_wav,
                need_student=True,
                need_whisper=True,
                training=True,
            )
            s_mel = feats["student_mel"]
            s_lens = feats["student_lens"]
            w_mel = feats["whisper_mel"]

            with torch.no_grad():
                t_out = teacher(w_mel, return_features=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                s_out = student.forward_offline(s_mel, mel_lengths=s_lens, return_aux=True)
                losses = criterion(
                    s_out,
                    targets=targets,
                    target_lens=t_lens,
                    confidences=confs,
                    teacher_logits=t_out["logits"],
                    teacher_feats=t_out["features_25hz"],
                    kl_scale=kl_scale,
                )

            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, float(d_cfg["grad_clip"]))
            optimizer.step()
            scheduler.step()
            global_step = (epoch - 1) * len(sampler) + steps
            update_ema(ema_student, student, decay=float(d_cfg["ema_decay"]), step=global_step)

            for k in totals:
                totals[k] += float(losses[k].item())
            steps += 1

        avg = {k: v / max(1, steps) for k, v in totals.items()}
        vram_gb = (
            torch.cuda.max_memory_allocated() / 1e9 if args.device.startswith("cuda") else 0.0
        )
        msg = (
            f"Epoch {epoch}/{epochs}: total={avg['total']:.4f} ctc={avg['ctc']:.4f} "
            f"feat={avg['feat']:.4f} kl={avg['kl']:.4f} | lr={scheduler.get_last_lr()[0]:.2e} "
            f"| peak_vram={vram_gb:.2f} GB"
        )
        val_wer = None
        if val_loader is not None:
            val_wer = evaluate_student_wer(ema_student, gpu_proc, val_loader, tok, args.device)
            msg += f" | val_ema_WER={val_wer:.2f}%"
        print(msg, flush=True)

        payload = {
            "model": student.state_dict(),
            "ema": ema_student.state_dict(),
            "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_wer": min(best_wer, val_wer) if val_wer is not None else best_wer,
        }
        torch.save(payload, out_dir / "latest.pt")
        if epoch % 5 == 0 or epoch == epochs:
            torch.save(
                {"model": student.state_dict(), "ema": ema_student.state_dict(), "epoch": epoch},
                out_dir / f"student_kd_ep{epoch:02d}.pt",
            )
        if val_wer is not None and val_wer < best_wer:
            best_wer = val_wer
            torch.save(
                {"model": student.state_dict(), "ema": ema_student.state_dict(), "epoch": epoch, "val_wer": val_wer},
                out_dir / "best.pt",
            )


if __name__ == "__main__":
    main()
