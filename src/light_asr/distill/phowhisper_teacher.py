"""Frozen vinai/PhoWhisper-large Encoder + Lightweight 25Hz BPE-256 CTC Bridge Teacher.

Bridges PhoWhisper-large (AED, 50Hz, 51.8k tokens, d=1280) to our 8M Student (CTC, 25Hz, 256 BPE):
  - Loads ONLY WhisperModel.encoder in BF16 (~1.27 GB VRAM on RTX 5060 Ti 16GB), 100% frozen.
  - Supports dynamic length bucketing (slices embed_positions[:T] instead of wasting 30s compute).
  - Attaches a ~3.5M-param CTC Bridge Adapter (50Hz -> 25Hz + 2 Gated-Conv blocks + Linear->256).
  - Returns BOTH multi-layer 25Hz pooled encoder features (d=1280) AND 25Hz BPE-256 CTC logits.
  - Also supports exporting compact Sparse Top-8 logits (~1.8 GB for 850h) for fast QAT fine-tuning.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class _BridgeConvBlock(nn.Module):
    def __init__(self, dim: int = 512, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm(x)
        v, g = self.pw1(h).chunk(2, dim=-1)
        h = v * torch.sigmoid(g)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.silu(h))
        return x + self.drop(h)


class CTCBridgeAdapter(nn.Module):
    """Trainable ~3.5M adapter mapping PhoWhisper-large 50Hz (d=1280) -> 25Hz BPE-256 logits."""

    def __init__(
        self,
        encoder_dim: int = 1280,
        hidden_dim: int = 512,
        vocab_size: int = 256,
        num_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Downsample 50Hz -> 25Hz
        self.down = nn.Conv1d(encoder_dim, hidden_dim, kernel_size=3, stride=2, padding=1)
        self.down_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(
            [_BridgeConvBlock(hidden_dim, kernel_size=7, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, enc_hidden: torch.Tensor) -> torch.Tensor:
        """enc_hidden: [B, T_50hz, encoder_dim] -> logits [B, T_25hz, vocab_size]."""
        h = self.down(enc_hidden.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.down_norm(h))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class PhoWhisperLargeCTCTeacher(nn.Module):
    """Frozen PhoWhisper-large Encoder + CTCBridgeAdapter for online or cached distillation."""

    def __init__(
        self,
        model_id: str = "vinai/PhoWhisper-large",
        vocab_size: int = 256,
        bridge_dim: int = 512,
        num_bridge_blocks: int = 2,
        feature_layers: tuple[int, int] = (16, 32),
        dynamic_length_bucketing: bool = True,
        encoder_module: nn.Module | None = None,
        encoder_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.feature_layers = feature_layers
        self.dynamic_length_bucketing = dynamic_length_bucketing

        if encoder_module is not None:
            # Allows unit testing with a lightweight mock encoder without downloading 3GB weights
            self.encoder = encoder_module
            self.encoder_dim = encoder_dim or 1280
        else:
            from transformers import WhisperModel

            whisper = WhisperModel.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
            self.encoder = whisper.encoder
            self.encoder_dim = int(whisper.config.d_model)
            del whisper.decoder
            import gc
            gc.collect()

        # Freeze encoder completely
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        self.bridge = CTCBridgeAdapter(
            encoder_dim=self.encoder_dim,
            hidden_dim=bridge_dim,
            vocab_size=vocab_size,
            num_blocks=num_bridge_blocks,
        )

    def _run_frozen_encoder(
        self, whisper_mel: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run frozen Whisper encoder supporting variable length (<30s) bucketing."""
        enc = self.encoder
        with torch.no_grad():
            if hasattr(enc, "conv1") and hasattr(enc, "embed_positions") and self.dynamic_length_bucketing:
                # Variable-length forward matching HF WhisperEncoder internals without 30s waste
                x = F.gelu(enc.conv1(whisper_mel))
                x = F.gelu(enc.conv2(x))
                x = x.permute(0, 2, 1)  # [B, T_50hz, D]
                t50 = x.shape[1]
                pos = enc.embed_positions.weight[:t50].to(dtype=x.dtype, device=x.device)
                h = x + pos
                picked: dict[int, torch.Tensor] = {}
                for idx, layer in enumerate(enc.layers, start=1):
                    out = layer(h, attention_mask=None)
                    h = out[0] if isinstance(out, tuple) else out
                    if idx in self.feature_layers:
                        picked[idx] = h
                h = enc.layer_norm(h)
                if self.feature_layers[-1] == len(enc.layers):
                    picked[self.feature_layers[-1]] = h
                feats = [picked.get(i, h) for i in self.feature_layers]
                return h, feats

            # Fallback standard HF encoder forward (expects 3000 frames or custom mock)
            out = enc(whisper_mel, output_hidden_states=True)
            last = out.last_hidden_state
            hs = out.hidden_states
            feats = [hs[min(i, len(hs) - 1)] for i in self.feature_layers]
            return last, feats

    @staticmethod
    def _pool_50hz_to_25hz(x: torch.Tensor) -> torch.Tensor:
        # [B, T_50, D] -> [B, T_25, D]
        t50 = x.shape[1]
        if t50 % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1))
        return F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)

    def forward(
        self,
        whisper_mel: torch.Tensor,
        return_features: bool = True,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Forward pass: whisper_mel [B, 80, T_100hz] -> 25Hz logits & 25Hz encoder features."""
        enc_dtype = next(self.encoder.parameters()).dtype
        last_h, raw_feats = self._run_frozen_encoder(whisper_mel.to(dtype=enc_dtype))
        logits = self.bridge(last_h.float())  # [B, T_25hz, V]
        res: dict[str, torch.Tensor | list[torch.Tensor]] = {"logits": logits}
        if return_features:
            res["features_25hz"] = [self._pool_50hz_to_25hz(f.float()) for f in raw_feats]
        return res

    @staticmethod
    def pack_sparse_topk(logits: torch.Tensor, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Compress [T_25hz, V] logits into Sparse Top-K (uint8 indices + float16 values)."""
        vals, idxs = torch.topk(logits.detach(), k=k, dim=-1)
        return idxs.cpu().numpy().astype(np.uint8), vals.cpu().numpy().astype(np.float16)

    @staticmethod
    def unpack_sparse_topk(
        idxs: np.ndarray, vals: np.ndarray, vocab_size: int = 256, fill_val: float = -15.0
    ) -> torch.Tensor:
        """Reconstruct dense [T_25hz, V] approximate logits from Sparse Top-K cache."""
        t = idxs.shape[0]
        dense = torch.full((t, vocab_size), fill_val, dtype=torch.float32)
        t_idx = torch.from_numpy(idxs.astype(np.int64))
        t_val = torch.from_numpy(vals.astype(np.float32))
        dense.scatter_(dim=-1, index=t_idx, src=t_val)
        return dense

    def save_bridge(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.bridge.state_dict(), p)

    def load_bridge(self, path: str | Path, map_location: str = "cpu") -> None:
        self.bridge.load_state_dict(torch.load(path, map_location=map_location, weights_only=True))
