"""100% NPU-native Stateful Gated-Branchformer (DFSMN-Conv + Causal EMA-SE) block.

All tensors are 4D NCHW [B, C, 1, T] with channels divisible by 32 for RKNPU2 NC1HWC2.
No dynamic Self-Attention MatMul; uses Conv2d + BatchNorm2d (foldable) + Add + Mul + SiLU/ReLU.

State packing per block (width = 25 columns along W dimension):
  - local DWConv(k=9, dil=1):     8 frames  (cols 0..7)   [B, d, 1, 8]
  - context DWConv(k=7, dil=2):  12 frames  (cols 8..19)  [B, d, 1, 12]
  - merge DWConv(k=3, dil=1):     2 frames on 2d channels -> packed as 4 cols on d channels
                                  (cols 20..23: first 2 cols = branch1, next 2 cols = branch2)
  - Causal EMA-SE running mean:   1 frame   (col 24)      [B, d, 1, 1]
Total per block: [B, d, 1, 25]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from light_asr.models.stem import make_activation


class CausalEMASE(nn.Module):
    """Causal Exponential Moving Average Squeeze-and-Excitation (4D NPU-native).

    Computes s_t = (1 - alpha) * s_{t-1} + alpha * x_t without dynamic loops in ONNX:
    - Streaming mode unrolls the fixed small chunk length (L=6 at 25Hz or L=3 at 12.5Hz)
      into elementary Mul/Add/Concat ops that fuse cleanly on RKNPU2.
    - Offline mode computes the exact same recurrence cleanly on GPU/CPU.
    """

    def __init__(
        self,
        dim: int,
        reduction: int = 4,
        alpha: float = 0.15,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        mid = max(16, (dim // reduction // 16) * 16)
        self.dim = dim
        self.alpha = float(alpha)
        self.fc1 = nn.Conv2d(dim, mid, kernel_size=(1, 1), bias=True)
        self.act = make_activation(activation)
        self.fc2 = nn.Conv2d(mid, dim, kernel_size=(1, 1), bias=True)
        self.gate = nn.Sigmoid()

    def _ema_offline(self, x: torch.Tensor) -> torch.Tensor:
        """Exact causal EMA s_t = (1 - alpha) * s_{t-1} + alpha * x_t, s_{-1} = 0.

        Uses exact lower-triangular matrix multiplication on chunks of 64 frames to stay
        fast on GPU while remaining mathematically identical to sequential recurrence.
        """
        b, c, h, t = x.shape
        a = self.alpha
        decay = 1.0 - a
        block = 64

        # Precompute [block, block] lower-triangular decay matrix M where
        # M[i, j] = a * decay^(i - j) for i >= j, and initial-state vector v[i] = decay^(i + 1)
        idx = torch.arange(block, device=x.device, dtype=x.dtype)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [block, block]
        mask = diff >= 0
        mat_full = torch.where(mask, a * (decay ** diff.clamp(min=0)), torch.zeros_like(diff))
        vec_full = decay ** (idx + 1)  # [block]

        state = torch.zeros(b, c, h, 1, device=x.device, dtype=x.dtype)
        outs = []
        for start in range(0, t, block):
            end = min(start + block, t)
            seg = x[:, :, :, start:end]  # [B, C, 1, L]
            seg_len = end - start
            m = mat_full[:seg_len, :seg_len]  # [L, L]
            v = vec_full[:seg_len].view(1, 1, 1, seg_len)  # [1, 1, 1, L]
            # seg_ema[..., i] = sum_{j<=i} seg[..., j] * m[i, j] + state * v[i]
            seg_ema = torch.matmul(seg, m.transpose(0, 1)) + state * v
            outs.append(seg_ema)
            state = seg_ema[:, :, :, -1:]
        return torch.cat(outs, dim=3)

    def forward_offline(self, x: torch.Tensor) -> torch.Tensor:
        s = self._ema_offline(x)
        scale = self.gate(self.fc2(self.act(self.fc1(s))))
        return x * scale

    def forward_streaming(
        self,
        x: torch.Tensor,
        ema_state: torch.Tensor,
        stride_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static-graph streaming EMA-SE over fixed small chunk length L (e.g., 6 or 3)."""
        t = int(x.shape[3])
        a = self.alpha
        decay = 1.0 - a

        s_prev = ema_state
        s_frames = []
        for i in range(t):
            xi = x[:, :, :, i : i + 1]
            s_prev = s_prev * decay + xi * a
            s_frames.append(s_prev)

        s = torch.cat(s_frames, dim=3)
        next_ema_state = s_frames[stride_len - 1]
        scale = self.gate(self.fc2(self.act(self.fc1(s))))
        return x * scale, next_ema_state


class StatefulGatedBranchformerBlock(nn.Module):
    """Dual-branch Conv/DFSMN block with optional 1-frame right lookahead in merge conv.

    When `merge_right_context=0` (default): strictly causal.
    When `merge_right_context=1` (used in the last 2 blocks of Stage 3): merge DWConv(k=3)
    uses symmetric (left=1, right=1) padding so 2 consecutive such blocks exploit the exact
    2-frame (80ms) lookahead at 25Hz while keeping bit-exact streaming equivalence!
    """

    STATE_WIDTH = 25  # 8 (local) + 12 (context) + 4 (merge 2*2) + 1 (EMA)

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        local_kernel: int = 9,
        context_kernel: int = 7,
        context_dilation: int = 2,
        merge_kernel: int = 3,
        se_reduction: int = 4,
        ema_alpha: float = 0.15,
        activation: str = "silu",
        dropout: float = 0.1,
        merge_right_context: int = 0,
    ) -> None:
        super().__init__()
        assert dim % 32 == 0, f"dim ({dim}) must be divisible by 32"
        assert ffn_dim % 32 == 0, f"ffn_dim ({ffn_dim}) must be divisible by 32"
        assert merge_right_context in (0, 1)

        self.dim = dim
        self.local_pad = local_kernel - 1
        self.ctx_pad = (context_kernel - 1) * context_dilation
        self.merge_right = merge_right_context
        self.merge_left = (merge_kernel - 1) - merge_right_context

        assert self.local_pad == 8 and self.ctx_pad == 12 and merge_kernel == 3, (
            "Default state packing assumes k_local=9, k_ctx=7/dil=2, k_merge=3"
        )

        # Branch 1: Local DW-Separable Conv2d
        self.b1_pw1 = nn.Conv2d(dim, dim, kernel_size=(1, 1), bias=False)
        self.b1_bn1 = nn.BatchNorm2d(dim)
        self.b1_act1 = make_activation(activation)
        self.b1_dw = nn.Conv2d(
            dim, dim, kernel_size=(1, local_kernel), groups=dim, padding=0, bias=False
        )
        self.b1_bn_dw = nn.BatchNorm2d(dim)
        self.b1_act_dw = make_activation(activation)
        self.b1_pw2 = nn.Conv2d(dim, dim, kernel_size=(1, 1), bias=False)
        self.b1_bn2 = nn.BatchNorm2d(dim)

        # Branch 2: Gated Long-Context DFSMN-style Dilated Conv (cgMLP/GLU)
        self.b2_pw1 = nn.Conv2d(dim, dim * 2, kernel_size=(1, 1), bias=False)
        self.b2_bn1 = nn.BatchNorm2d(dim * 2)
        self.b2_gate_act = nn.Sigmoid()
        self.b2_dw = nn.Conv2d(
            dim,
            dim,
            kernel_size=(1, context_kernel),
            dilation=(1, context_dilation),
            groups=dim,
            padding=0,
            bias=False,
        )
        self.b2_bn_dw = nn.BatchNorm2d(dim)
        self.b2_act_dw = make_activation(activation)
        self.b2_pw2 = nn.Conv2d(dim, dim, kernel_size=(1, 1), bias=False)
        self.b2_bn2 = nn.BatchNorm2d(dim)

        # Merge + Causal EMA-SE
        self.merge_dw = nn.Conv2d(
            dim * 2,
            dim * 2,
            kernel_size=(1, merge_kernel),
            groups=dim * 2,
            padding=0,
            bias=False,
        )
        self.merge_bn_dw = nn.BatchNorm2d(dim * 2)
        self.merge_pw = nn.Conv2d(dim * 2, dim, kernel_size=(1, 1), bias=False)
        self.merge_bn_pw = nn.BatchNorm2d(dim)
        self.merge_act = make_activation(activation)
        self.se = CausalEMASE(
            dim=dim, reduction=se_reduction, alpha=ema_alpha, activation=activation
        )
        self.drop1 = nn.Dropout(dropout)

        # FFN
        self.ffn_pw1 = nn.Conv2d(dim, ffn_dim, kernel_size=(1, 1), bias=False)
        self.ffn_bn1 = nn.BatchNorm2d(ffn_dim)
        self.ffn_act = make_activation(activation)
        self.drop_ffn = nn.Dropout(dropout)
        self.ffn_pw2 = nn.Conv2d(ffn_dim, dim, kernel_size=(1, 1), bias=False)
        self.ffn_bn2 = nn.BatchNorm2d(dim)
        self.drop2 = nn.Dropout(dropout)
        if self.merge_right == 1:
            self.register_buffer("_zero_right1", torch.zeros(1, dim * 2, 1, 1))

    def forward_offline(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        # Branch 1
        b1 = self.b1_act1(self.b1_bn1(self.b1_pw1(x)))
        b1 = F.pad(b1, (self.local_pad, 0))
        b1 = self.b1_act_dw(self.b1_bn_dw(self.b1_dw(b1)))
        b1 = self.b1_bn2(self.b1_pw2(b1))

        # Branch 2 (GLU + Dilated Causal DWConv)
        b2_in = self.b2_bn1(self.b2_pw1(x))
        b2_val, b2_gate = torch.split(b2_in, self.dim, dim=1)
        b2 = b2_val * self.b2_gate_act(b2_gate)
        b2 = F.pad(b2, (self.ctx_pad, 0))
        b2 = self.b2_act_dw(self.b2_bn_dw(self.b2_dw(b2)))
        b2 = self.b2_bn2(self.b2_pw2(b2))

        # Merge + Causal EMA-SE
        merged = torch.cat([b1, b2], dim=1)
        merged = F.pad(merged, (self.merge_left, self.merge_right))
        merged = self.merge_bn_dw(self.merge_dw(merged))
        merged = self.merge_act(self.merge_bn_pw(self.merge_pw(merged)))
        merged = self.se.forward_offline(merged)
        x = residual + self.drop1(merged)

        # FFN
        ffn = self.ffn_act(self.ffn_bn1(self.ffn_pw1(x)))
        ffn = self.ffn_bn2(self.ffn_pw2(self.drop_ffn(ffn)))
        x = x + self.drop2(ffn)
        return x

    def forward_streaming(
        self,
        x: torch.Tensor,
        block_state: torch.Tensor,
        stride_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming forward consuming & returning packed [B, dim, 1, 25] state."""
        residual = x

        # Unpack block_state [B, dim, 1, 25]
        c_local = block_state[:, :, :, 0:8]
        c_ctx = block_state[:, :, :, 8:20]
        c_merge_b1 = block_state[:, :, :, 20:22]
        c_merge_b2 = block_state[:, :, :, 22:24]
        c_ema = block_state[:, :, :, 24:25]

        # Branch 1
        b1 = self.b1_act1(self.b1_bn1(self.b1_pw1(x)))
        b1_cat = torch.cat([c_local, b1], dim=3)
        next_c_local = b1_cat[:, :, :, stride_len : stride_len + 8]
        b1 = self.b1_act_dw(self.b1_bn_dw(self.b1_dw(b1_cat)))
        b1 = self.b1_bn2(self.b1_pw2(b1))

        # Branch 2
        b2_in = self.b2_bn1(self.b2_pw1(x))
        b2_val, b2_gate = torch.split(b2_in, self.dim, dim=1)
        b2 = b2_val * self.b2_gate_act(b2_gate)
        b2_cat = torch.cat([c_ctx, b2], dim=3)
        next_c_ctx = b2_cat[:, :, :, stride_len : stride_len + 12]
        b2 = self.b2_act_dw(self.b2_bn_dw(self.b2_dw(b2_cat)))
        b2 = self.b2_bn2(self.b2_pw2(b2))

        # Merge (either strictly causal [left=2, right=0] or lookahead [left=1, right=1])
        merged_raw = torch.cat([b1, b2], dim=1)  # [B, 2*dim, 1, L]
        c_merge = torch.cat([c_merge_b1, c_merge_b2], dim=1)  # [B, 2*dim, 1, 2]
        if self.merge_right == 0:
            merged_cat = torch.cat([c_merge, merged_raw], dim=3)
            next_c_merge = merged_cat[:, :, :, stride_len : stride_len + 2]
            merged = self.merge_bn_dw(self.merge_dw(merged_cat))
        else:
            # Uses 1 frame left cache (col 1 of c_merge) and 1 frame right lookahead from chunk.
            # Last output frame pads 1 zero on right; frames 0..(L-2) are 100% bit-exact!
            c_left1 = c_merge[:, :, :, 1:2]
            merged_cat = torch.cat([c_left1, merged_raw], dim=3)
            # Save 2 frames ending at stride_len (col 1 will be left1 for next chunk)
            # merged_cat has indices: 0 = frame(-1), 1..stride_len = frames(0..stride_len-1)
            next_c_merge = merged_cat[:, :, :, stride_len - 1 : stride_len + 1]
            # Static Concat with constant zero buffer (avoids ONNX ConstantOfShape/Pad for RKNPU2)
            merged_padded = torch.cat([merged_cat, self._zero_right1.to(dtype=merged_cat.dtype)], dim=3)
            merged = self.merge_bn_dw(self.merge_dw(merged_padded))

        next_c_merge_b1, next_c_merge_b2 = torch.split(next_c_merge, self.dim, dim=1)

        merged = self.merge_act(self.merge_bn_pw(self.merge_pw(merged)))
        merged, next_c_ema = self.se.forward_streaming(merged, c_ema, stride_len=stride_len)
        x = residual + merged

        # FFN
        ffn = self.ffn_act(self.ffn_bn1(self.ffn_pw1(x)))
        ffn = self.ffn_bn2(self.ffn_pw2(ffn))
        x = x + ffn

        next_state = torch.cat(
            [next_c_local, next_c_ctx, next_c_merge_b1, next_c_merge_b2, next_c_ema],
            dim=3,
        )
        return x, next_state
