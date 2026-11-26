"""2-Scale Stateful Gated-Branchformer Encoder + Self-Conditioned CTC (~8.01M params).

Architecture summary (all dims multiples of 32 for RKNPU2 INT8):
  - Stage 0 (Stem):   [B, 1, 80, T] -> [B, 192, 1, T/4]   (25Hz, 40ms/frame)
  - Stage 1:          3x Gated-Branchformer (dim=192)     (25Hz) + SC-CTC Head 1
  - Downsample 2x:    Causal Conv2d(192->256, k=1x3, s=2) (12.5Hz, 80ms/frame)
  - Stage 2:          5x Gated-Branchformer (dim=256)     (12.5Hz) + SC-CTC Head 2 (after blk 2)
  - Upsample 2x:      Nearest repeat 2x + PW(256->192) + Skip Add from Stage 1 (25Hz)
  - Stage 3:          3x Gated-Branchformer (dim=192)     (25Hz, last 2 blks use +1 right ctx = 80ms)
  - Final CTC Head:   Pointwise Conv2d(192 -> vocab_size) (25Hz)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from light_asr.models.branchformer_block import StatefulGatedBranchformerBlock
from light_asr.models.stem import TimeFreqConvStem, make_activation


@dataclass
class StageSpec:
    num_blocks: int
    dim: int
    ffn_dim: int
    local_kernel: int = 9
    context_kernel: int = 7
    context_dilation: int = 2
    merge_kernel: int = 3
    se_reduction: int = 4
    ema_alpha: float = 0.15


@dataclass
class ModelConfig:
    n_mels: int = 80
    vocab_size: int = 256
    activation: str = "silu"
    stem_channels: int = 32
    stem_out_dim: int = 192
    stage1: StageSpec = None  # type: ignore[assignment]
    stage2: StageSpec = None  # type: ignore[assignment]
    stage3: StageSpec = None  # type: ignore[assignment]
    sc_ctc_enabled: bool = True
    sc_ctc_stage2_after_block: int = 2
    dropout: float = 0.1
    stride_frames_25hz: int = 4
    lookahead_frames_25hz: int = 2

    def __post_init__(self) -> None:
        if self.stage1 is None:
            self.stage1 = StageSpec(3, 192, 576, ema_alpha=0.15)
        if self.stage2 is None:
            self.stage2 = StageSpec(5, 256, 768, ema_alpha=0.25)
        if self.stage3 is None:
            self.stage3 = StageSpec(3, 192, 576, ema_alpha=0.15)


def load_model_config(yaml_path: str | Path) -> ModelConfig:
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    m = raw["model"]
    st = raw.get("streaming", {})
    stages = m["stages"]
    return ModelConfig(
        n_mels=int(m["n_mels"]),
        vocab_size=int(m["vocab_size"]),
        activation=str(m.get("activation", "silu")),
        stem_channels=int(m["stem"]["conv_channels"]),
        stem_out_dim=int(m["stem"]["out_dim"]),
        stage1=StageSpec(**stages["stage1"]),
        stage2=StageSpec(**stages["stage2"]),
        stage3=StageSpec(**stages["stage3"]),
        sc_ctc_enabled=bool(m.get("sc_ctc", {}).get("enabled", True)),
        sc_ctc_stage2_after_block=int(m.get("sc_ctc", {}).get("stage2_after_block", 2)),
        dropout=float(m.get("dropout", 0.1)),
        stride_frames_25hz=int(st.get("stride_frames_100hz", 16)) // 4,
        lookahead_frames_25hz=int(st.get("lookahead_frames_100hz", 8)) // 4,
    )


class SelfConditionedCTCHead(nn.Module):
    """Self-Conditioned CTC module: projects hidden -> logits -> softmax -> residual back."""

    def __init__(self, dim: int, vocab_size: int) -> None:
        super().__init__()
        self.to_logits = nn.Conv2d(dim, vocab_size, kernel_size=(1, 1), bias=True)
        self.from_probs = nn.Conv2d(vocab_size, dim, kernel_size=(1, 1), bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.to_logits(x)
        probs = F.softmax(logits, dim=1)
        conditioned = x + self.from_probs(probs)
        return conditioned, logits


class LightASRModel(nn.Module):
    """Full 2-Scale Stateful Gated-Branchformer + SC-CTC model (~8.01M params)."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg

        self.stem = TimeFreqConvStem(
            n_mels=c.n_mels,
            conv_channels=c.stem_channels,
            out_dim=c.stem_out_dim,
            activation=c.activation,
        )

        # Stage 1 (25Hz, strictly causal)
        self.stage1 = nn.ModuleList(
            [
                StatefulGatedBranchformerBlock(
                    dim=c.stage1.dim,
                    ffn_dim=c.stage1.ffn_dim,
                    local_kernel=c.stage1.local_kernel,
                    context_kernel=c.stage1.context_kernel,
                    context_dilation=c.stage1.context_dilation,
                    merge_kernel=c.stage1.merge_kernel,
                    se_reduction=c.stage1.se_reduction,
                    ema_alpha=c.stage1.ema_alpha,
                    activation=c.activation,
                    dropout=c.dropout,
                    merge_right_context=0,
                )
                for _ in range(c.stage1.num_blocks)
            ]
        )
        self.sc_ctc1 = (
            SelfConditionedCTCHead(c.stage1.dim, c.vocab_size) if c.sc_ctc_enabled else None
        )

        # Downsample 25Hz -> 12.5Hz (causal Conv2d k=1x3, stride=1x2, left pad=2)
        self.down_conv = nn.Conv2d(
            c.stage1.dim, c.stage2.dim, kernel_size=(1, 3), stride=(1, 2), padding=0, bias=False
        )
        self.down_bn = nn.BatchNorm2d(c.stage2.dim)
        self.down_act = make_activation(c.activation)

        # Stage 2 (12.5Hz, strictly causal)
        self.stage2 = nn.ModuleList(
            [
                StatefulGatedBranchformerBlock(
                    dim=c.stage2.dim,
                    ffn_dim=c.stage2.ffn_dim,
                    local_kernel=c.stage2.local_kernel,
                    context_kernel=c.stage2.context_kernel,
                    context_dilation=c.stage2.context_dilation,
                    merge_kernel=c.stage2.merge_kernel,
                    se_reduction=c.stage2.se_reduction,
                    ema_alpha=c.stage2.ema_alpha,
                    activation=c.activation,
                    dropout=c.dropout,
                    merge_right_context=0,
                )
                for _ in range(c.stage2.num_blocks)
            ]
        )
        self.sc_ctc2 = (
            SelfConditionedCTCHead(c.stage2.dim, c.vocab_size) if c.sc_ctc_enabled else None
        )

        # Upsample 12.5Hz -> 25Hz (nearest repeat 2x + PW Conv + skip add from Stage 1)
        self.up_proj = nn.Conv2d(c.stage2.dim, c.stage3.dim, kernel_size=(1, 1), bias=False)
        self.up_bn = nn.BatchNorm2d(c.stage3.dim)
        self.up_act = make_activation(c.activation)

        # Stage 3 (25Hz): last 2 blocks use merge_right_context=1 -> exact 2-frame (80ms) lookahead
        s3_blocks = []
        for idx in range(c.stage3.num_blocks):
            right_ctx = 1 if idx >= (c.stage3.num_blocks - c.lookahead_frames_25hz) else 0
            s3_blocks.append(
                StatefulGatedBranchformerBlock(
                    dim=c.stage3.dim,
                    ffn_dim=c.stage3.ffn_dim,
                    local_kernel=c.stage3.local_kernel,
                    context_kernel=c.stage3.context_kernel,
                    context_dilation=c.stage3.context_dilation,
                    merge_kernel=c.stage3.merge_kernel,
                    se_reduction=c.stage3.se_reduction,
                    ema_alpha=c.stage3.ema_alpha,
                    activation=c.activation,
                    dropout=c.dropout,
                    merge_right_context=right_ctx,
                )
            )
        self.stage3 = nn.ModuleList(s3_blocks)

        # Final CTC Head (25Hz): [B, 192, 1, T] -> [B, vocab_size, 1, T]
        self.head = nn.Conv2d(c.stage3.dim, c.vocab_size, kernel_size=(1, 1), bias=True)

        # State packing channel slices for single packed 4D state tensor [B, C_state, 1, 25]
        # Note: down_conv needs 2 frames on stage1.dim (192) -> packed as an extra 192-ch slice
        # where cols 0..1 hold down_conv cache (cols 2..24 unused/zero) for a clean 1-tensor layout.
        self._state_channel_dims: list[int] = (
            [c.stage1.dim] * c.stage1.num_blocks
            + [c.stage1.dim]  # down_conv cache (uses cols 0:2)
            + [c.stage2.dim] * c.stage2.num_blocks
            + [c.stage3.dim] * c.stage3.num_blocks
        )
        self.total_state_channels = sum(self._state_channel_dims)
        self.state_width = StatefulGatedBranchformerBlock.STATE_WIDTH

    def init_state(
        self, batch_size: int = 1, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.total_state_channels,
            1,
            self.state_width,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _upsample_2x(x: torch.Tensor, target_len: int) -> torch.Tensor:
        """NPU-friendly 2x temporal nearest repeat: [B, C, 1, T2] -> [B, C, 1, 2*T2]."""
        b, c, _, t2 = x.shape
        # Stack along new dim & reshape -> compiles to simple Concat/Reshape/Resize on RKNN
        x_up = torch.cat([x.unsqueeze(4), x.unsqueeze(4)], dim=4).reshape(b, c, 1, t2 * 2)
        if x_up.shape[3] > target_len:
            x_up = x_up[:, :, :, :target_len]
        return x_up

    def forward_offline(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        """Full-utterance training forward (100% mathematically equivalent to streaming).

        Args:
            mel: [B, 1, 80, T_100hz]
            mel_lengths: optional [B] lengths at 100Hz
            return_aux: include SC-CTC intermediate logits and stage hidden features for KD.
        """
        x = self.stem.forward_offline(mel)  # [B, 192, 1, T25]
        t25 = x.shape[3]

        # Pad to even T25 for 2x downsampling parity
        pad_even = t25 % 2
        if pad_even:
            x = F.pad(x, (0, 1))
        t25_even = x.shape[3]

        # Stage 1 (25Hz)
        for blk in self.stage1:
            x = blk.forward_offline(x)
        sc_logits1 = None
        if self.sc_ctc1 is not None:
            x, sc_logits1 = self.sc_ctc1(x)
        h_s1 = x

        # Downsample 25Hz -> 12.5Hz (causal left pad=2)
        h2 = self.down_act(self.down_bn(self.down_conv(F.pad(h_s1, (2, 0)))))

        # Stage 2 (12.5Hz)
        sc_logits2 = None
        for idx, blk in enumerate(self.stage2):
            h2 = blk.forward_offline(h2)
            if self.sc_ctc2 is not None and idx == self.cfg.sc_ctc_stage2_after_block:
                h2, sc_logits2 = self.sc_ctc2(h2)
        h_s2 = h2

        # Upsample 12.5Hz -> 25Hz + Skip Add
        h_up = self.up_act(self.up_bn(self.up_proj(self._upsample_2x(h_s2, t25_even))))
        x = h_s1 + h_up

        # Stage 3 (25Hz)
        for blk in self.stage3:
            x = blk.forward_offline(x)
        h_s3 = x

        logits = self.head(h_s3)
        if pad_even:
            logits = logits[:, :, :, :t25]
            h_s3 = h_s3[:, :, :, :t25]
            if sc_logits1 is not None:
                sc_logits1 = sc_logits1[:, :, :, :t25]

        out_lengths = self.stem.output_length(mel_lengths) if mel_lengths is not None else None
        out: dict[str, Any] = {
            "logits": logits,  # [B, V, 1, T25]
            "lengths": out_lengths,
        }
        if return_aux:
            out["sc_logits1"] = sc_logits1  # [B, V, 1, T25]
            out["sc_logits2"] = sc_logits2  # [B, V, 1, T12.5]
            out["feat_s2"] = h_s2  # [B, 256, 1, T12.5]
            out["feat_s3"] = h_s3  # [B, 192, 1, T25]
        return out

    def forward_streaming(
        self,
        mel_chunk: torch.Tensor,
        state_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-graph streaming forward (2-in / 2-out for ONNX & RKNPU2).

        Args:
            mel_chunk: [B, 1, 80, 27] (3 left_overlap + 16 stride + 8 lookahead @ 100Hz)
            state_in:  [B, total_state_channels, 1, 25]
        Returns:
            logits:    [B, vocab_size, 1, 4] (4 stride frames @ 25Hz)
            state_out: [B, total_state_channels, 1, 25]
        """
        stride25 = self.cfg.stride_frames_25hz  # 4
        stride12 = stride25 // 2  # 2

        slices = torch.split(state_in, self._state_channel_dims, dim=1)
        next_states: list[torch.Tensor] = []
        s_idx = 0

        # Stage 0: 2D Stem ([B, 1, 80, 27] -> [B, 192, 1, 6])
        x = self.stem.forward_streaming(mel_chunk)

        # Stage 1 (25Hz, L=6 -> stride=4)
        for blk in self.stage1:
            x, ns = blk.forward_streaming(x, slices[s_idx], stride_len=stride25)
            next_states.append(ns)
            s_idx += 1
        if self.sc_ctc1 is not None:
            x, _ = self.sc_ctc1(x)
        h_s1 = x

        # Downsample 2x (causal k=1x3, s=1x2, cache=2 frames on cols 0:2)
        down_state = slices[s_idx]
        s_idx += 1
        c_down = down_state[:, :, :, 0:2]
        down_cat = torch.cat([c_down, h_s1], dim=3)  # len = 2 + 6 = 8 -> out len = 3
        next_c_down = down_cat[:, :, :, stride25 : stride25 + 2]
        # Pad cols 2..25 with zeros from down_state[:, :, :, 2:25] (already zero) to keep shape
        next_down_state = torch.cat([next_c_down, down_state[:, :, :, 2:]], dim=3)
        next_states.append(next_down_state)
        h2 = self.down_act(self.down_bn(self.down_conv(down_cat)))  # [B, 256, 1, 3]

        # Stage 2 (12.5Hz, L=3 -> stride=2)
        for idx, blk in enumerate(self.stage2):
            h2, ns = blk.forward_streaming(h2, slices[s_idx], stride_len=stride12)
            next_states.append(ns)
            s_idx += 1
            if self.sc_ctc2 is not None and idx == self.cfg.sc_ctc_stage2_after_block:
                h2, _ = self.sc_ctc2(h2)

        # Upsample 2x ([B, 256, 1, 3] -> [B, 192, 1, 6]) + Skip Add
        h_up = self.up_act(self.up_bn(self.up_proj(self._upsample_2x(h2, h_s1.shape[3]))))
        x = h_s1 + h_up

        # Stage 3 (25Hz, L=6 -> stride=4; last 2 blocks exploit the 2 lookahead frames)
        for blk in self.stage3:
            x, ns = blk.forward_streaming(x, slices[s_idx], stride_len=stride25)
            next_states.append(ns)
            s_idx += 1

        # Slice exact stride output frames (first 4 frames @ 25Hz)
        logits = self.head(x[:, :, :, :stride25])
        state_out = torch.cat(next_states, dim=1)
        return logits, state_out

    def count_parameters(self) -> dict[str, int]:
        def _n(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters())

        s1 = _n(self.stage1)
        s2 = _n(self.down_conv) + _n(self.down_bn) + _n(self.stage2) + _n(self.up_proj) + _n(self.up_bn)
        s3 = _n(self.stage3)
        sc_head = _n(self.sc_ctc1) + _n(self.sc_ctc2) + _n(self.head)
        stem = _n(self.stem)
        return {
            "stem": stem,
            "stage1": s1,
            "stage2": s2,
            "stage3": s3,
            "sc_and_head": sc_head,
            "total": stem + s1 + s2 + s3 + sc_head,
        }
