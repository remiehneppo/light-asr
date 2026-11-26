"""Tests for Blank-Aware Shift-Tolerant CTC-KD, Cosine Feature KD & PhoWhisper CTC Bridge."""

from __future__ import annotations

import torch
from torch import nn

from light_asr.distill.losses import BlankAwareShiftKLLoss, DistillationLoss, DistillLossConfig
from light_asr.distill.phowhisper_teacher import PhoWhisperLargeCTCTeacher
from light_asr.distill.pseudo_label import AntiHallucinationFilter
from light_asr.models.encoder import LightASRModel, load_model_config


def test_shift_tolerant_kl_rewards_shifted_alignment():
    """When Student emits identical CTC spikes 1 frame (+40ms) later than non-causal Teacher,
    Delayed-KD with shift_offsets=(0,1,2) must achieve near-zero loss instead of huge penalty!
    """
    b, t, v = 2, 20, 32
    t_logits = torch.full((b, t, v), -5.0)
    t_logits[:, :, 0] = 4.0  # blank dominant
    # Non-blank spikes at frames 4, 10, 15
    for pos, tok in [(4, 5), (10, 12), (15, 20)]:
        t_logits[:, pos, 0] = -4.0
        t_logits[:, pos, tok] = 6.0

    # Student emits same spikes shifted by +1 frame
    s_logits = torch.full((b, t, v), -5.0)
    s_logits[:, :, 0] = 4.0
    for pos, tok in [(5, 5), (11, 12), (16, 20)]:
        s_logits[:, pos, 0] = -4.0
        s_logits[:, pos, tok] = 6.0

    lens = torch.tensor([t, t])
    loss_no_shift = BlankAwareShiftKLLoss(shift_offsets=(0,))(s_logits, t_logits, lens)
    loss_with_shift = BlankAwareShiftKLLoss(shift_offsets=(0, 1, 2))(s_logits, t_logits, lens)

    assert float(loss_with_shift) < 0.05
    assert float(loss_no_shift) > 10.0 * float(loss_with_shift)


def test_full_distillation_loss_and_sparse_topk():
    class _MockWhisperEncoder(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.conv = nn.Conv1d(80, d, kernel_size=3, stride=2, padding=1)

        def forward(self, mel: torch.Tensor, output_hidden_states: bool = True):
            h = self.conv(mel).transpose(1, 2)  # [B, T50, D]
            return type("Out", (), {"last_hidden_state": h, "hidden_states": [h, h]})()

    teacher = PhoWhisperLargeCTCTeacher(
        vocab_size=256,
        bridge_dim=128,
        num_bridge_blocks=1,
        feature_layers=(0, 1),
        dynamic_length_bucketing=False,
        encoder_module=_MockWhisperEncoder(128),
        encoder_dim=128,
    )

    cfg = load_model_config("configs/model_branchformer_8m.yaml")
    student = LightASRModel(cfg)
    criterion = DistillationLoss(
        DistillLossConfig(),
        student_feat_dims=[cfg.stage2.dim, cfg.stage3.dim],
        teacher_dim=128,
    )

    mel_s = torch.randn(2, 1, 80, 96)
    mel_w = torch.randn(2, 80, 96)
    lens = torch.tensor([96, 80])
    targets = torch.tensor([5, 10, 12, 8, 9, 15], dtype=torch.long)
    t_lens = torch.tensor([3, 3], dtype=torch.long)

    t_out = teacher(mel_w, return_features=True)
    s_out = student.forward_offline(mel_s, mel_lengths=lens, return_aux=True)
    losses = criterion(
        s_out,
        targets=targets,
        target_lens=t_lens,
        confidences=torch.tensor([0.9, 0.8]),
        teacher_logits=t_out["logits"],
        teacher_feats=t_out["features_25hz"],
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    # Sparse Top-8 roundtrip check
    idxs, vals = PhoWhisperLargeCTCTeacher.pack_sparse_topk(t_out["logits"][0], k=8)
    assert idxs.dtype.name == "uint8" and vals.dtype.name == "float16"
    recon = PhoWhisperLargeCTCTeacher.unpack_sparse_topk(idxs, vals, vocab_size=256)
    assert recon.shape == t_out["logits"][0].shape


def test_anti_hallucination_filter():
    f = AntiHallucinationFilter()
    ok_good, conf, norm = f.score_and_validate("Xin chào Việt Nam hôm nay", duration_sec=2.0, avg_logprob=-0.2)
    assert ok_good and conf >= 0.7 and norm == "xin chào việt nam hôm nay"

    ok_rep, _, _ = f.score_and_validate("cảm ơn cảm ơn cảm ơn cảm ơn cảm ơn", duration_sec=3.0)
    assert not ok_rep
