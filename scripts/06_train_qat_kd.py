"""Phase 2D: BN Folding + RKNPU2-aligned QAT-KD Fine-tuning -> ONNX Export."""

from __future__ import annotations

import argparse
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
from light_asr.export.export_onnx import export_streaming_onnx, quantize_onnx_dynamic_x86
from light_asr.models.encoder import LightASRModel, load_model_config
from light_asr.models.qat import prepare_model_for_qat


@torch.no_grad()
def _eval_greedy_wer(
    model: torch.nn.Module,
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
        out = model.forward_offline(s_mel, mel_lengths=s_lens, return_aux=False)
        logits = out["logits"].squeeze(2).transpose(1, 2)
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
    ap.add_argument("--cmvn", default=None)
    ap.add_argument("--student-ckpt", required=True)
    ap.add_argument("--bridge-ckpt", required=True)
    ap.add_argument("--model-config", default="configs/model_branchformer_8m.yaml")
    ap.add_argument("--distill-config", default="configs/distill_phowhisper.yaml")
    ap.add_argument("--noise-dir", default=None)
    ap.add_argument("--rir-dir", default=None)
    ap.add_argument("--out-dir", default="checkpoints/student_qat_kd")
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
    t_cfg, q_cfg, a_cfg = d_raw["teacher"], d_raw["qat"], d_raw["augmentation"]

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

    batch_max_sec = float(args.batch_max_seconds or q_cfg.get("batch_max_seconds", 280.0))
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

    base_student = LightASRModel(m_cfg)
    ckpt = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
    base_student.load_state_dict(ckpt.get("ema", ckpt.get("model", ckpt)))

    if val_loader is not None:
        fp32_wer = _eval_greedy_wer(base_student.to(args.device), gpu_proc, val_loader, tok, args.device)
        print(f"Pre-QAT FP32 val_greedy_WER = {fp32_wer:.2f}%", flush=True)
        base_student.cpu()

    # BN Folding + RKNPU2-matched FakeQuantize (NO CLE for SiLU!)
    qat_student = prepare_model_for_qat(
        base_student,
        weight_bits=int(q_cfg["weight_bits"]),
        act_bits=int(q_cfg["act_bits"]),
        keep_first_last_high_precision=bool(q_cfg["keep_first_last_high_precision"]),
    ).to(args.device)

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

    loss_cfg = DistillLossConfig(
        lambda_ctc=float(q_cfg["lambda_ctc"]),
        lambda_feat=float(q_cfg["lambda_feat"]),
        lambda_kl=float(q_cfg["lambda_kl"]),
        kl_temperature=float(d_raw["distill"]["kl_temperature"]),
        kl_blank_weight=float(d_raw["distill"]["kl_blank_weight"]),
        kl_shift_offsets=tuple(d_raw["distill"]["kl_shift_offsets"]),
    )
    criterion = DistillationLoss(
        loss_cfg,
        student_feat_dims=[m_cfg.stage2.dim, m_cfg.stage3.dim],
        teacher_dim=teacher.encoder_dim,
    ).to(args.device)

    optimizer = torch.optim.AdamW(
        list(qat_student.parameters()) + list(criterion.parameters()), lr=float(q_cfg["lr"])
    )

    qat_epochs = int(args.epochs or q_cfg["epochs"])
    best_qat_wer = 999.0
    for epoch in range(1, qat_epochs + 1):
        sampler.set_epoch(epoch)
        qat_student.train()
        total = 0.0
        steps = 0
        for batch in tqdm(loader, desc=f"QAT-KD Epoch {epoch}/{qat_epochs}"):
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

            s_out = qat_student.forward_offline(s_mel, mel_lengths=s_lens, return_aux=True)
            losses = criterion(
                s_out,
                targets=targets,
                target_lens=t_lens,
                confidences=confs,
                teacher_logits=t_out["logits"],
                teacher_feats=t_out["features_25hz"],
            )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(qat_student.parameters(), 3.0)
            optimizer.step()
            total += float(losses["total"].item())
            steps += 1
        msg = f"QAT Epoch {epoch}/{qat_epochs}: loss={total / max(1, steps):.4f}"
        if val_loader is not None:
            q_wer = _eval_greedy_wer(qat_student, gpu_proc, val_loader, tok, args.device)
            msg += f" | val_qat_WER={q_wer:.2f}%"
            if q_wer <= best_qat_wer:
                best_qat_wer = q_wer
                torch.save(qat_student.state_dict(), out_dir / "student_qat_best.pt")
        print(msg, flush=True)

    torch.save(qat_student.state_dict(), out_dir / "student_qat.pt")
    if (out_dir / "student_qat_best.pt").exists():
        qat_student.load_state_dict(
            torch.load(out_dir / "student_qat_best.pt", map_location="cpu", weights_only=True)
        )
    onnx_fp32 = export_streaming_onnx(qat_student, out_dir / "student_qat_streaming.onnx", fold_bn=False)
    quantize_onnx_dynamic_x86(onnx_fp32, out_dir / "student_qat_streaming_int8_x86.onnx")
    print(f"Exported QAT-KD streaming ONNX models -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
