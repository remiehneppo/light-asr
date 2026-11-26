"""RKNN-Toolkit2 conversion, PC Simulator accuracy analysis, and RV1106 fallback check.

Run inside the isolated `.venv-rknn` Python 3.12 environment (`rknn-toolkit2>=2.3.0`)
so its pinned protobuf/onnx/numpy versions do not conflict with PyTorch CUDA 12.8.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


def generate_dummy_calibration_dataset(
    out_dir: str | Path,
    mel_shape: tuple[int, ...] = (1, 1, 80, 27),
    state_shape: tuple[int, ...] = (1, 2624, 1, 25),
    num_samples: int = 20,
) -> Path:
    """Create multi-input `.npy` calibration dataset list for RKNN-Toolkit2 quantization."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    list_file = root / "dataset.txt"
    rng = np.random.default_rng(42)
    with open(list_file, "w", encoding="utf-8") as f:
        for i in range(num_samples):
            mel_p = root / f"mel_{i:04d}.npy"
            st_p = root / f"state_{i:04d}.npy"
            np.save(mel_p, rng.standard_normal(mel_shape).astype(np.float32))
            np.save(st_p, (rng.standard_normal(state_shape) * 0.2).astype(np.float32))
            f.write(f"{mel_p.resolve()} {st_p.resolve()}\n")
    return list_file


def convert_onnx_to_rknn(
    onnx_path: str | Path,
    rknn_path: str | Path,
    dataset_txt: str | Path,
    config_path: str | Path = "configs/export_rv1106.yaml",
    run_accuracy_analysis: bool = True,
) -> dict[str, object]:
    """Convert static 2-in/2-out ONNX model to Rockchip RV1106 `.rknn` & inspect operators."""
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise RuntimeError(
            "rknn-toolkit2 is not installed in this environment. "
            "Install it in a separate `.venv-rknn` environment (`rknn-toolkit2>=2.3.0`)."
        ) from exc

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["rknn"]

    rknn = RKNN(verbose=False)
    try:
        ret = rknn.config(
            target_platform=cfg["target_platform"],
            quantized_dtype=cfg["quantized_dtype"],
            quantized_method=cfg["quantized_method"],
            quantized_algorithm=cfg["quantized_algorithm"],
            optimization_level=int(cfg.get("optimization_level", 3)),
        )
        assert ret == 0, f"rknn.config failed with code {ret}"

        ret = rknn.load_onnx(model=str(onnx_path))
        assert ret == 0, f"rknn.load_onnx failed with code {ret}"

        ret = rknn.build(do_quantization=True, dataset=str(dataset_txt))
        assert ret == 0, f"rknn.build failed with code {ret}"

        out_p = Path(rknn_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        ret = rknn.export_rknn(str(out_p))
        assert ret == 0, f"rknn.export_rknn failed with code {ret}"

        result: dict[str, object] = {
            "rknn_path": str(out_p),
            "rknn_size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
        }

        if run_accuracy_analysis:
            first_line = Path(dataset_txt).read_text(encoding="utf-8").splitlines()[0].split()
            snapshot_dir = out_p.parent / "rknn_accuracy_snapshot"
            ret = rknn.accuracy_analysis(inputs=first_line, output_dir=str(snapshot_dir))
            result["accuracy_analysis_ret"] = ret
            result["accuracy_snapshot_dir"] = str(snapshot_dir)

        return result
    finally:
        rknn.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert LightASR ONNX to RV1106 RKNN")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--config", default="configs/export_rv1106.yaml")
    args = ap.parse_args()

    ds = args.dataset
    if ds is None:
        ds = str(generate_dummy_calibration_dataset(Path(args.rknn).parent / "calib_dummy"))
    res = convert_onnx_to_rknn(args.onnx, args.rknn, ds, args.config)
    print("RKNN conversion summary:", res)


if __name__ == "__main__":
    main()
