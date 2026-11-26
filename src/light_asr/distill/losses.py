"""Distillation losses specifically engineered for CTC & QAT-KD from non-causal PhoWhisper.

Fixes the two classic CTC-KD failure modes identified in v2:
  1. Blank-Frame Dominance: down-weights blank-dominant teacher frames (0.1x) vs non-blank (1.0x).
  2. Spike Emission Shift: Delayed-KD evaluates small forward shifts tau in {0, +1, +2} frames
     (0, +40ms, +80ms) so the causal+80ms Student is not punished for natural emission lag vs
     the bidirectional PhoWhisper-large teacher.
  3. Quantization-Safe Feature KD: uses Cosine Distance (scale-invariant) instead of raw MSE.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class DistillLossConfig:
    lambda_ctc: float = 0.35
    sc_ctc_weight: float = 0.30
    lambda_feat: float = 0.25
    lambda_kl: float = 0.40
    kl_temperature: float = 2.0
    kl_blank_weight: float = 0.1
    kl_shift_offsets: tuple[int, ...] = (0, 1, 2)
    blank_id: int = 0


class BlankAwareShiftKLLoss(nn.Module):
    """Blank-weighted, shift-tolerant frame-level KL divergence for CTC distillation."""

    def __init__(
        self,
        temperature: float = 2.0,
        blank_weight: float = 0.1,
        shift_offsets: tuple[int, ...] = (0, 1, 2),
        blank_id: int = 0,
        blank_prob_threshold: float = 0.90,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.blank_weight = blank_weight
        self.shift_offsets = shift_offsets
        self.blank_id = blank_id
        self.blank_prob_threshold = blank_prob_threshold

    def forward(
        self,
        student_logits: torch.Tensor,  # [B, T, V]
        teacher_logits: torch.Tensor,  # [B, T, V]
        lengths: torch.Tensor,         # [B]
    ) -> torch.Tensor:
        t_min = min(student_logits.shape[1], teacher_logits.shape[1])
        s_log = student_logits[:, :t_min, :].float()
        t_log = teacher_logits[:, :t_min, :].detach().float()

        # Mask valid frames [B, T]
        idx = torch.arange(t_min, device=s_log.device).unsqueeze(0)
        valid_mask = (idx < lengths.clamp(max=t_min).unsqueeze(1)).float()

        # Blank-aware per-frame weight: 1.0 on speech/non-blank spikes, blank_weight on blanks
        with torch.no_grad():
            t_prob_blank = F.softmax(t_log, dim=-1)[:, :, self.blank_id]
            frame_w = torch.where(
                t_prob_blank >= self.blank_prob_threshold,
                torch.full_like(t_prob_blank, self.blank_weight),
                torch.ones_like(t_prob_blank),
            )

        temp = self.temperature
        t_probs = F.softmax(t_log / temp, dim=-1)
        s_log_probs = F.log_softmax(s_log / temp, dim=-1)

        # Evaluate each candidate shift tau: align teacher(t) with student(t + tau)
        shift_losses = []
        for tau in self.shift_offsets:
            if tau >= t_min:
                continue
            if tau == 0:
                tp = t_probs
                slp = s_log_probs
                w = valid_mask * frame_w
            else:
                tp = t_probs[:, :-tau, :]
                slp = s_log_probs[:, tau:, :]
                w = valid_mask[:, tau:] * frame_w[:, :-tau]

            # Per-frame KL [B, T']
            kl_frame = F.kl_div(slp, tp, reduction="none").sum(dim=-1)
            # Utterance-wise mean KL [B]
            utt_kl = (kl_frame * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-6)
            shift_losses.append(utt_kl)

        # Pick minimum-KL shift per utterance (soft-tolerant to Student emission lag)
        stacked = torch.stack(shift_losses, dim=0)  # [num_shifts, B]
        best_utt_kl, _ = stacked.min(dim=0)
        return best_utt_kl.mean() * (temp * temp)


class CosineFeatureKDLoss(nn.Module):
    """Scale-invariant multi-layer Cosine Similarity Feature KD (QAT INT8 friendly)."""

    def __init__(self, student_dims: list[int], teacher_dim: int = 1280) -> None:
        super().__init__()
        self.projectors = nn.ModuleList(
            [nn.Linear(s_dim, teacher_dim, bias=False) for s_dim in student_dims]
        )

    def forward(
        self,
        student_feats: list[torch.Tensor],  # each [B, T_i, D_s]
        teacher_feats: list[torch.Tensor],  # each [B, T_25hz, D_t]
        lengths_25hz: torch.Tensor,
    ) -> torch.Tensor:
        total = torch.tensor(0.0, device=lengths_25hz.device)
        for proj, sf, tf in zip(self.projectors, student_feats, teacher_feats):
            # If student feature is 12.5Hz (e.g. Stage 2), align teacher to its length via avg_pool
            tf_aligned = tf.detach()
            if sf.shape[1] < tf_aligned.shape[1] and tf_aligned.shape[1] // max(1, sf.shape[1]) == 2:
                if tf_aligned.shape[1] % 2 == 1:
                    tf_aligned = F.pad(tf_aligned, (0, 0, 0, 1))
                tf_aligned = F.avg_pool1d(tf_aligned.transpose(1, 2), 2, 2).transpose(1, 2)
                lens = torch.div(lengths_25hz + 1, 2, rounding_mode="floor")
            else:
                lens = lengths_25hz

            t_min = min(sf.shape[1], tf_aligned.shape[1])
            s_proj = proj(sf[:, :t_min, :].float())
            t_ref = tf_aligned[:, :t_min, :].float()

            cos = F.cosine_similarity(s_proj, t_ref, dim=-1, eps=1e-6)  # [B, T]
            idx = torch.arange(t_min, device=sf.device).unsqueeze(0)
            mask = (idx < lens.clamp(max=t_min).unsqueeze(1)).float()
            loss = ((1.0 - cos) * mask).sum() / mask.sum().clamp(min=1.0)
            total = total + loss
        return total / max(1, len(self.projectors))


class DistillationLoss(nn.Module):
    """Unified SC-CTC + Multi-layer Cosine Feature KD + Blank-Aware Shift KL Loss."""

    def __init__(
        self,
        cfg: DistillLossConfig | None = None,
        student_feat_dims: list[int] | None = None,
        teacher_dim: int = 1280,
    ) -> None:
        super().__init__()
        self.cfg = cfg or DistillLossConfig()
        self.ctc_fn = nn.CTCLoss(blank=self.cfg.blank_id, reduction="none", zero_infinity=True)
        self.kl_fn = BlankAwareShiftKLLoss(
            temperature=self.cfg.kl_temperature,
            blank_weight=self.cfg.kl_blank_weight,
            shift_offsets=self.cfg.kl_shift_offsets,
            blank_id=self.cfg.blank_id,
        )
        self.feat_fn = (
            CosineFeatureKDLoss(student_feat_dims, teacher_dim=teacher_dim)
            if student_feat_dims
            else None
        )

    def _weighted_ctc(
        self,
        logits_bvt: torch.Tensor,  # [B, V, 1, T]
        lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lens: torch.Tensor,
        confidences: torch.Tensor | None = None,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits_bvt.float().squeeze(2).permute(2, 0, 1), dim=-1)  # [T, B, V]
        per_utt = self.ctc_fn(log_probs, targets, lengths, target_lens)
        # Normalize by target length for balanced gradient across short/long utterances
        per_utt = per_utt / target_lens.clamp(min=1).float()
        if confidences is not None:
            return (per_utt * confidences.float()).sum() / confidences.float().sum().clamp(min=1e-6)
        return per_utt.mean()

    def forward(
        self,
        student_out: dict[str, torch.Tensor],
        targets: torch.Tensor,
        target_lens: torch.Tensor,
        confidences: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,        # [B, T_25, V]
        teacher_feats: list[torch.Tensor] | None = None,   # list of [B, T_25, D_t]
        kl_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        c = self.cfg
        lens25 = student_out["lengths"]

        loss_ctc = self._weighted_ctc(
            student_out["logits"], lens25, targets, target_lens, confidences
        )
        if student_out.get("sc_logits1") is not None:
            loss_sc1 = self._weighted_ctc(
                student_out["sc_logits1"], lens25, targets, target_lens, confidences
            )
            loss_ctc = loss_ctc + c.sc_ctc_weight * loss_sc1
        if student_out.get("sc_logits2") is not None:
            lens12 = torch.div(lens25 + 1, 2, rounding_mode="floor")
            # Only apply SC-CTC2 on utterances long enough for 12.5Hz alignment
            if bool((lens12 >= target_lens).all()):
                loss_sc2 = self._weighted_ctc(
                    student_out["sc_logits2"], lens12, targets, target_lens, confidences
                )
                loss_ctc = loss_ctc + c.sc_ctc_weight * loss_sc2

        loss_kl = torch.tensor(0.0, device=loss_ctc.device)
        if teacher_logits is not None and c.lambda_kl > 0.0 and kl_scale > 0.0:
            s_btv = student_out["logits"].squeeze(2).transpose(1, 2)  # [B, T, V]
            loss_kl = self.kl_fn(s_btv, teacher_logits, lens25)

        loss_feat = torch.tensor(0.0, device=loss_ctc.device)
        if (
            self.feat_fn is not None
            and teacher_feats is not None
            and c.lambda_feat > 0.0
            and "feat_s2" in student_out
            and "feat_s3" in student_out
        ):
            s_feats = [
                student_out["feat_s2"].squeeze(2).transpose(1, 2),  # [B, T12, 256]
                student_out["feat_s3"].squeeze(2).transpose(1, 2),  # [B, T25, 192]
            ]
            loss_feat = self.feat_fn(s_feats, teacher_feats, lens25)

        total = (
            c.lambda_ctc * loss_ctc
            + c.lambda_feat * loss_feat
            + (c.lambda_kl * kl_scale) * loss_kl
        )
        return {
            "total": total,
            "ctc": loss_ctc.detach(),
            "feat": loss_feat.detach(),
            "kl": loss_kl.detach(),
        }
