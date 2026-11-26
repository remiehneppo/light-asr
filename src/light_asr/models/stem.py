"""2D Time-Frequency Convolutional Stem (4x temporal subsampling, 25Hz).

Input shape:  [B, 1, 80, T_in]
Output shape: [B, out_dim, 1, T_out]

For bit-exact streaming equivalence with zero stem cache:
- Offline mode pads 3 frames on the left (stem_left_overlap = 3) before conv1/conv2.
- Streaming mode feeds T_in = 4 * T_out + 3 frames (e.g., 27 frames -> 6 frames @ 25Hz:
  4 stride frames + 2 lookahead frames) directly from the CPU Mel ring buffer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "relu6":
        return nn.ReLU6(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class TimeFreqConvStem(nn.Module):
    """2D Conv stem preserving frequency-shift equivariance for F0 pitch contours."""

    LEFT_OVERLAP = 3  # 2x valid Conv2d(k=3, s=2) requires 4*T_out + 3 input frames

    def __init__(
        self,
        n_mels: int = 80,
        conv_channels: int = 32,
        out_dim: int = 192,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        assert n_mels % 8 == 0, f"n_mels ({n_mels}) must be divisible by 8"
        assert conv_channels % 16 == 0, f"conv_channels ({conv_channels}) must align to 16"
        assert out_dim % 32 == 0, f"out_dim ({out_dim}) must align to 32 for RKNPU2"

        self.n_mels = n_mels
        self.conv_channels = conv_channels
        self.out_dim = out_dim

        # Layer 1: [B, 1, 80, T_in] -> [B, 32, 40, (T_in - 3)//2 + 1]
        # Frequency padding=1 (symmetric), Time padding=0 (valid/causal via left overlap)
        self.conv1 = nn.Conv2d(
            1, conv_channels, kernel_size=(3, 3), stride=(2, 2), padding=(1, 0), bias=False
        )
        self.bn1 = nn.BatchNorm2d(conv_channels)
        self.act1 = make_activation(activation)

        # Layer 2: [B, 32, 40, T1] -> [B, 32, 20, (T1 - 3)//2 + 1] (4x time subsample = 25Hz)
        self.conv2 = nn.Conv2d(
            conv_channels,
            conv_channels,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 0),
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(conv_channels)
        self.act2 = make_activation(activation)

        # Layer 3: Frequency-only DW-Separable Conv2d (3x1) -> [B, 32, 10, T_out]
        # Zero temporal span so it introduces no temporal overlap/delay.
        self.dw_freq = nn.Conv2d(
            conv_channels,
            conv_channels,
            kernel_size=(3, 1),
            stride=(2, 1),
            padding=(1, 0),
            groups=conv_channels,
            bias=False,
        )
        self.bn3_dw = nn.BatchNorm2d(conv_channels)
        self.pw_freq = nn.Conv2d(conv_channels, conv_channels, kernel_size=(1, 1), bias=False)
        self.bn3_pw = nn.BatchNorm2d(conv_channels)
        self.act3 = make_activation(activation)

        # Flatten [B, 32, 10, T_out] -> [B, 320, 1, T_out] -> [B, out_dim, 1, T_out]
        flat_dim = conv_channels * (n_mels // 8)
        self.proj = nn.Conv2d(flat_dim, out_dim, kernel_size=(1, 1), bias=False)
        self.bn_proj = nn.BatchNorm2d(out_dim)
        self.act_proj = make_activation(activation)

    def _forward_valid(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        x = self.bn3_dw(self.dw_freq(x))
        x = self.act3(self.bn3_pw(self.pw_freq(x)))
        b, c, f, t = x.shape
        x = x.reshape(b, c * f, 1, t)
        x = self.act_proj(self.bn_proj(self.proj(x)))
        return x

    def forward_offline(self, mel: torch.Tensor) -> torch.Tensor:
        """Offline forward on [B, 1, 80, T]. Pads 3 frames on left for exact streaming parity."""
        x = F.pad(mel, (self.LEFT_OVERLAP, 0))
        return self._forward_valid(x)

    def forward_streaming(self, mel_chunk: torch.Tensor) -> torch.Tensor:
        """Streaming forward on pre-overlapped [B, 1, 80, 4*T_out + 3] (e.g., T=27 -> 6)."""
        return self._forward_valid(mel_chunk)

    def output_length(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute 25Hz output frame lengths for offline padded inputs."""
        # After left pad of 3: L_pad = L + 3
        # conv1: (L_pad - 3)//2 + 1 = L//2 + 1
        # conv2: ((L//2 + 1) - 3)//2 + 1 = (L//2 - 2)//2 + 1 = L//4
        return torch.div(input_lengths, 4, rounding_mode="floor")
