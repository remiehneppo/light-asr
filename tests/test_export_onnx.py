"""Tests for static 2-in/2-out ONNX export and PyTorch vs ONNX Runtime streaming parity."""

from __future__ import annotations

from pathlib import Path

from light_asr.export.export_onnx import (
    export_streaming_onnx,
    quantize_onnx_dynamic_x86,
    verify_onnx_equivalence,
)
from light_asr.models.encoder import LightASRModel, load_model_config


def test_onnx_export_and_runtime_parity(tmp_path: Path):
    cfg = load_model_config("configs/model_branchformer_8m.yaml")
    model = LightASRModel(cfg).eval()

    onnx_fp32 = tmp_path / "student_streaming.onnx"
    export_streaming_onnx(model, onnx_fp32, opset_version=13, fold_bn=True)
    assert onnx_fp32.exists()

    diffs = verify_onnx_equivalence(model, onnx_fp32, num_chunks=4, atol=1e-4)
    assert diffs["max_logit_diff"] < 1e-4
    assert diffs["max_state_diff"] < 1e-4

    onnx_int8 = tmp_path / "student_streaming_int8.onnx"
    quantize_onnx_dynamic_x86(onnx_fp32, onnx_int8)
    assert onnx_int8.exists()
    assert onnx_int8.stat().st_size < onnx_fp32.stat().st_size * 0.45
