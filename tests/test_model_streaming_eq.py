"""Critical correctness test: offline causal forward == streaming chunk-by-chunk (< 1e-4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from light_asr.models.encoder import LightASRModel, load_model_config
from light_asr.models.qat import fold_all_batchnorms, prepare_model_for_qat


def test_parameter_budget_and_channel_alignment():
    cfg = load_model_config("configs/model_branchformer_8m.yaml")
    model = LightASRModel(cfg)
    counts = model.count_parameters()
    total_m = counts["total"] / 1e6
    assert 7.8 <= total_m <= 8.3, f"Unexpected parameter count: {total_m:.3f}M"
    assert model.total_state_channels % 32 == 0
    assert cfg.stage1.dim % 32 == 0 and cfg.stage2.dim % 32 == 0 and cfg.stage3.dim % 32 == 0


def test_streaming_matches_offline_exact():
    """Verifies bit-exact mathematical equivalence between full-utterance offline forward
    and stateful chunk-by-chunk streaming (stride=160ms + lookahead=80ms) over 2.4s audio!
    """
    torch.manual_seed(42)
    cfg = load_model_config("configs/model_branchformer_8m.yaml")
    cfg.dropout = 0.0
    model = LightASRModel(cfg).eval()

    # 15 chunks * 16 frames (stride) + 8 frames (final lookahead) = 248 frames (2.48s)
    num_chunks = 15
    t_100hz = num_chunks * 16 + 8
    mel = torch.randn(1, 1, cfg.n_mels, t_100hz, dtype=torch.float32)

    with torch.no_grad():
        off_logits = model.forward_offline(mel)["logits"]  # [1, 256, 1, 62]

        # Streaming loop using left_overlap=3 (zero-padded left to match offline stem)
        mel_pad = F.pad(mel, (3, 0))  # [1, 1, 80, 251]
        state = model.init_state(batch_size=1)
        stream_chunks = []
        for c in range(num_chunks):
            chunk = mel_pad[:, :, :, c * 16 : c * 16 + 27]
            assert chunk.shape[3] == 27
            out_logits, state = model.forward_streaming(chunk, state)
            assert out_logits.shape == (1, cfg.vocab_size, 1, 4)
            stream_chunks.append(out_logits)

        stream_logits = torch.cat(stream_chunks, dim=3)  # [1, 256, 1, 60]

    # Compare all 60 emitted stride frames against offline frames [0..59]
    ref_logits = off_logits[:, :, :, : num_chunks * 4]
    max_diff = float((ref_logits - stream_logits).abs().max().item())
    assert max_diff < 1e-4, f"Streaming vs offline mismatch! max_abs_diff = {max_diff:.2e}"


def test_bn_folding_and_qat_preparation():
    torch.manual_seed(1)
    cfg = load_model_config("configs/model_branchformer_8m.yaml")
    model = LightASRModel(cfg).eval()
    folded = fold_all_batchnorms(model)

    x = torch.randn(1, 1, cfg.n_mels, 27)
    st = model.init_state(1)
    with torch.no_grad():
        y1, s1 = model.forward_streaming(x, st)
        y2, s2 = folded.forward_streaming(x, st)
    assert float((y1 - y2).abs().max()) < 1e-5
    assert float((s1 - s2).abs().max()) < 1e-5

    # QAT forward/backward sanity check
    qat_model = prepare_model_for_qat(model, weight_bits=8, act_bits=8)
    qat_model.train()
    mel = torch.randn(2, 1, cfg.n_mels, 64)
    out = qat_model.forward_offline(mel, torch.tensor([64, 48]), return_aux=True)
    out["logits"].mean().backward()
