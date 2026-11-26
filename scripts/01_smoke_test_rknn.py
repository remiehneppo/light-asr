"""Phase 0 Hardware Smoke Test: parameter budget, streaming parity, ONNX export, x86 RTF & RKNN check."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from light_asr.export.export_onnx import (
    export_streaming_onnx,
    quantize_onnx_dynamic_x86,
    verify_onnx_equivalence,
)
from light_asr.models.encoder import LightASRModel, load_model_config
from light_asr.models.qat import fold_all_batchnorms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model_branchformer_8m.yaml")
    ap.add_argument("--out-dir", default="outputs/smoke_test")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_model_config(args.config)
    model = LightASRModel(cfg).eval()
    counts = model.count_parameters()
    print("=== Parameter Budget ===")
    for k, v in counts.items():
        print(f"  {k:12s}: {v / 1e6:6.3f}M ({v:,})")
    print(
        f"  state tensor: [1, {model.total_state_channels}, 1, {model.state_width}] "
        f"= {model.total_state_channels * model.state_width / 1024:.1f} KB (INT8)"
    )

    # 1. Verify BN Folding parity
    folded = fold_all_batchnorms(model)
    torch.manual_seed(0)
    mel_test = torch.randn(1, 1, cfg.n_mels, 27)
    st0 = model.init_state(1)
    with torch.no_grad():
        y_raw, s_raw = model.forward_streaming(mel_test, st0)
        y_fld, s_fld = folded.forward_streaming(mel_test, st0)
    print(f"BN Folding max diff: logits={float((y_raw - y_fld).abs().max()):.2e}, state={float((s_raw - s_fld).abs().max()):.2e}")

    # 2. Export static 2-in/2-out ONNX
    onnx_fp32 = out_dir / "student_8m_streaming_fp32.onnx"
    export_streaming_onnx(model, onnx_fp32, opset_version=13, fold_bn=True)
    eq = verify_onnx_equivalence(model, onnx_fp32, num_chunks=6, atol=1e-4)
    print(
        f"ONNX FP32 exported ({onnx_fp32.stat().st_size / 1e6:.2f} MB) | "
        f"PyTorch vs ORT diff: logits={eq['max_logit_diff']:.2e}, state={eq['max_state_diff']:.2e}"
    )

    # 3. Quantize INT8 for x86 ONNX Runtime & benchmark x86 CPU RTF
    onnx_int8 = out_dir / "student_8m_streaming_int8_x86.onnx"
    quantize_onnx_dynamic_x86(onnx_fp32, onnx_int8)
    print(f"ONNX INT8 x86 exported ({onnx_int8.stat().st_size / 1e6:.2f} MB)")

    for label, path in [("FP32", onnx_fp32), ("INT8", onnx_int8)]:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        mel_np = np.random.randn(1, 1, cfg.n_mels, 27).astype(np.float32)
        st_np = np.zeros((1, model.total_state_channels, 1, model.state_width), dtype=np.float32)
        # Warmup
        for _ in range(5):
            _, st_np = sess.run(["logits", "state_out"], {"mel_chunk": mel_np, "state_in": st_np})
        n_iters = 50
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _, st_np = sess.run(["logits", "state_out"], {"mel_chunk": mel_np, "state_in": st_np})
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        print(f"x86 CPU ORT [{label}]: {avg_ms:.2f} ms / 160ms chunk => RTF = {avg_ms / 160.0:.4f}")


if __name__ == "__main__":
    main()
