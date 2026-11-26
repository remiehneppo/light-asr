"""Static 2-Input / 2-Output ONNX export, simplification, x86 INT8 quantization & verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from light_asr.models.encoder import LightASRModel
from light_asr.models.qat import fold_all_batchnorms, strip_qat_wrappers
from light_asr.models.streaming_wrapper import StreamingExportWrapper


def export_streaming_onnx(
    model: LightASRModel,
    onnx_path: str | Path,
    opset_version: int = 13,
    fold_bn: bool = True,
) -> Path:
    """Export folded LightASRModel to static 2-in/2-out ONNX for RKNPU2 & ONNX Runtime.

    Inputs:
      - mel_chunk: [1, 1, 80, 27] (3 left_overlap + 16 stride + 8 lookahead @ 100Hz)
      - state_in:  [1, C_state, 1, 25]
    Outputs:
      - logits:    [1, vocab_size, 1, 4]
      - state_out: [1, C_state, 1, 25]
    """
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_model = strip_qat_wrappers(model)
    if fold_bn:
        export_model = fold_all_batchnorms(export_model)
    export_model.eval().cpu()

    wrapper = StreamingExportWrapper(export_model)
    wrapper.eval()

    c = export_model.cfg
    t_in = 4 * (c.stride_frames_25hz + c.lookahead_frames_25hz) + 3  # 27
    dummy_mel = torch.randn(1, 1, c.n_mels, t_in, dtype=torch.float32)
    dummy_state = export_model.init_state(batch_size=1, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_mel, dummy_state),
        str(out_path),
        input_names=["mel_chunk", "state_in"],
        output_names=["logits", "state_out"],
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))

    # Strip no-op Identity nodes left by folded BatchNorm2d layers for cleaner RKNPU2 graphs
    id_map: dict[str, str] = {}
    kept_nodes = []
    for node in onnx_model.graph.node:
        if node.op_type == "Identity":
            src = node.input[0]
            while src in id_map:
                src = id_map[src]
            id_map[node.output[0]] = src
        else:
            for idx, inp in enumerate(node.input):
                if inp in id_map:
                    node.input[idx] = id_map[inp]
            kept_nodes.append(node)
    if id_map:
        del onnx_model.graph.node[:]
        onnx_model.graph.node.extend(kept_nodes)
        for out_vi in onnx_model.graph.output:
            if out_vi.name in id_map:
                out_vi.name = id_map[out_vi.name]

    onnx_model = onnx.shape_inference.infer_shapes(onnx_model)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(out_path))

    # Optional onnxsim simplification if installed
    try:
        import onnxsim

        sim_model, ok = onnxsim.simplify(onnx_model)
        if ok:
            onnx.save(sim_model, str(out_path))
    except ImportError:
        pass

    return out_path


def verify_onnx_equivalence(
    model: LightASRModel,
    onnx_path: str | Path,
    num_chunks: int = 6,
    atol: float = 1e-4,
) -> dict[str, float]:
    """Compare PyTorch streaming forward vs ONNX Runtime across multiple sequential chunks."""
    ref_model = fold_all_batchnorms(strip_qat_wrappers(model)).eval().cpu()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    c = ref_model.cfg
    t_in = 4 * (c.stride_frames_25hz + c.lookahead_frames_25hz) + 3
    pt_state = ref_model.init_state(batch_size=1, dtype=torch.float32)
    ort_state = pt_state.numpy().copy()

    max_logit_diff = 0.0
    max_state_diff = 0.0

    torch.manual_seed(123)
    for _ in range(num_chunks):
        mel = torch.randn(1, 1, c.n_mels, t_in, dtype=torch.float32)
        with torch.no_grad():
            pt_logits, pt_state = ref_model.forward_streaming(mel, pt_state)
        ort_logits, ort_state = sess.run(
            ["logits", "state_out"],
            {"mel_chunk": mel.numpy(), "state_in": ort_state},
        )
        max_logit_diff = max(
            max_logit_diff, float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
        )
        max_state_diff = max(
            max_state_diff, float(np.max(np.abs(pt_state.numpy() - ort_state)))
        )

    assert max_logit_diff <= atol, f"ONNX logit diff {max_logit_diff:.2e} > {atol}"
    assert max_state_diff <= atol, f"ONNX state diff {max_state_diff:.2e} > {atol}"
    return {"max_logit_diff": max_logit_diff, "max_state_diff": max_state_diff}


def quantize_onnx_dynamic_x86(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
) -> Path:
    """Create INT8 quantized ONNX for fast x86 CPU benchmarking via ONNX Runtime."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = Path(int8_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(out_path),
        weight_type=QuantType.QInt8,
    )
    return out_path
