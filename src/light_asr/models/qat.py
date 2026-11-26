"""BatchNorm Folding & RKNPU2-aligned Quantization-Aware Training (LSQ+/FakeQuantize).

Deliberately omits Cross-Layer Equalization (CLE) when using SiLU activations because SiLU
violates positive scaling equivariance (SiLU(s*x) != s*SiLU(x)). Instead uses BN folding
followed by RKNPU2-matched quantization observers:
  - Weights:     Symmetric Per-Channel INT8 ([-127, 127], zero_point = 0)
  - Activations: Asymmetric Per-Tensor INT8 ([-128, 127], EMA MinMax / learned step)
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn


def fuse_conv_bn_weights(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Mathematically fold BatchNorm2d into a preceding Conv2d layer."""
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        w = conv.weight
        b = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)
        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight if bn.affine else torch.ones_like(mean)
        beta = bn.bias if bn.affine else torch.zeros_like(mean)
        inv_std = torch.rsqrt(var + bn.eps)
        scale = gamma * inv_std

        fused.weight.copy_(w * scale.view(-1, 1, 1, 1))
        fused.bias.copy_((b - mean) * scale + beta)
    return fused


def fold_all_batchnorms(model: nn.Module) -> nn.Module:
    """Return a deep copy of LightASRModel with every Conv2d+BatchNorm2d pair folded."""
    m = copy.deepcopy(model)
    m.eval()

    pairs = [
        # TimeFreqConvStem
        ("conv1", "bn1"),
        ("conv2", "bn2"),
        ("dw_freq", "bn3_dw"),
        ("pw_freq", "bn3_pw"),
        ("proj", "bn_proj"),
        # StatefulGatedBranchformerBlock
        ("b1_pw1", "b1_bn1"),
        ("b1_dw", "b1_bn_dw"),
        ("b1_pw2", "b1_bn2"),
        ("b2_pw1", "b2_bn1"),
        ("b2_dw", "b2_bn_dw"),
        ("b2_pw2", "b2_bn2"),
        ("merge_dw", "merge_bn_dw"),
        ("merge_pw", "merge_bn_pw"),
        ("ffn_pw1", "ffn_bn1"),
        ("ffn_pw2", "ffn_bn2"),
        # Encoder down/up
        ("down_conv", "down_bn"),
        ("up_proj", "up_bn"),
    ]

    for mod in m.modules():
        for conv_name, bn_name in pairs:
            if hasattr(mod, conv_name) and hasattr(mod, bn_name):
                conv = getattr(mod, conv_name)
                bn = getattr(mod, bn_name)
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    setattr(mod, conv_name, fuse_conv_bn_weights(conv, bn))
                    setattr(mod, bn_name, nn.Identity())
    return m


class FakeQuantPerChannelWeight(nn.Module):
    """Symmetric Per-Channel FakeQuantize matching RKNPU2 INT8 weights."""

    def __init__(self, num_channels: int, num_bits: int = 8) -> None:
        super().__init__()
        self.qmax = (1 << (num_bits - 1)) - 1  # 127 for INT8
        self.register_buffer("scale", torch.ones(num_channels, 1, 1, 1))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
        scale = max_abs / self.qmax
        self.scale.copy_(scale)
        w_q = torch.clamp(torch.round(w / scale), -self.qmax, self.qmax)
        # Straight-Through Estimator (STE)
        return w + (w_q * scale - w).detach()


class FakeQuantPerTensorActivation(nn.Module):
    """Asymmetric Per-Tensor EMA Min/Max FakeQuantize matching RKNPU2 activations."""

    def __init__(self, num_bits: int = 8, ema_decay: float = 0.99) -> None:
        super().__init__()
        self.qmin = -(1 << (num_bits - 1))      # -128
        self.qmax = (1 << (num_bits - 1)) - 1   # 127
        self.ema_decay = ema_decay
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            cur_min = x.detach().min()
            cur_max = x.detach().max()
            if not bool(self.initialized.item()):
                self.min_val.copy_(cur_min)
                self.max_val.copy_(cur_max)
                self.initialized.fill_(True)
            else:
                self.min_val.mul_(self.ema_decay).add_(cur_min * (1.0 - self.ema_decay))
                self.max_val.mul_(self.ema_decay).add_(cur_max * (1.0 - self.ema_decay))

        rmin = torch.minimum(self.min_val, torch.tensor(0.0, device=x.device, dtype=x.dtype))
        rmax = torch.maximum(self.max_val, torch.tensor(1e-6, device=x.device, dtype=x.dtype))
        scale = (rmax - rmin).clamp(min=1e-8) / float(self.qmax - self.qmin)
        zp = torch.clamp(torch.round(self.qmin - rmin / scale), self.qmin, self.qmax)

        x_q = torch.clamp(torch.round(x / scale) + zp, self.qmin, self.qmax)
        x_dq = (x_q - zp) * scale
        return x + (x_dq - x).detach()


class QATConv2d(nn.Module):
    """Conv2d wrapped with RKNPU2-compatible Per-Channel W / Per-Tensor A FakeQuant."""

    def __init__(self, conv: nn.Conv2d, weight_bits: int = 8, act_bits: int = 8) -> None:
        super().__init__()
        self.conv = conv
        self.w_quant = FakeQuantPerChannelWeight(conv.out_channels, num_bits=weight_bits)
        self.a_quant = FakeQuantPerTensorActivation(num_bits=act_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.a_quant(x)
        w_q = self.w_quant(self.conv.weight)
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )


def prepare_model_for_qat(
    model: nn.Module,
    weight_bits: int = 8,
    act_bits: int = 8,
    keep_first_last_high_precision: bool = True,
) -> nn.Module:
    """Fold all BatchNorm2d layers and replace Conv2d modules with QATConv2d."""
    folded = fold_all_batchnorms(model)
    high_prec_names = {"stem.conv1", "head"} if keep_first_last_high_precision else set()

    def _replace(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d):
                wb = 16 if full in high_prec_names else weight_bits
                ab = 16 if full in high_prec_names else act_bits
                setattr(module, name, QATConv2d(child, weight_bits=wb, act_bits=ab))
            else:
                _replace(child, full)

    _replace(folded)
    return folded


def strip_qat_wrappers(model: nn.Module) -> nn.Module:
    """Unwrap QATConv2d back to plain folded nn.Conv2d for clean FP32/RKNN calibration export."""
    clean = copy.deepcopy(model)

    def _unwrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, QATConv2d):
                setattr(module, name, child.conv)
            else:
                _unwrap(child)

    _unwrap(clean)
    return clean
