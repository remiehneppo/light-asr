"""Static 2-Input / 2-Output wrapper for ONNX and RKNN export."""

from __future__ import annotations

import torch
from torch import nn

from light_asr.models.encoder import LightASRModel


class StreamingExportWrapper(nn.Module):
    """Wraps LightASRModel.forward_streaming as standard forward(mel_chunk, state_in)."""

    def __init__(self, model: LightASRModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        mel_chunk: torch.Tensor,
        state_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_streaming(mel_chunk, state_in)
