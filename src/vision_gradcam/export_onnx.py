"""ONNX FP32 export, static QDQ INT8 quantization, numerical parity, and latency benchmarking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

from vision_gradcam.config import IMAGE_SIZE


class _NumpyCalibrationReader(CalibrationDataReader):
    """Feeds validation batches to ONNX Runtime static INT8 quantizer."""

    def __init__(self, input_name: str, samples: np.ndarray, batch_size: int = 32) -> None:
        self._batches = [
            {input_name: samples[i : i + batch_size].astype(np.float32)}
            for i in range(0, len(samples), batch_size)
        ]
        self._iter = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._batches)


def export_to_onnx_fp32(model: nn.Module, output_path: Path) -> Path:
    """Export a PyTorch vision model to ONNX FP32 with dynamic batch axis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    return output_path


def quantize_onnx_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    calibration_samples: np.ndarray | None = None,
) -> tuple[Path, str]:
    """Quantize an ONNX FP32 CNN to INT8 using static QDQ quantization (fallback: dynamic)."""
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if calibration_samples is not None and len(calibration_samples) >= 16:
        try:
            reader = _NumpyCalibrationReader("image", calibration_samples)
            quantize_static(
                model_input=str(fp32_onnx_path),
                model_output=str(int8_onnx_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            )
            return int8_onnx_path, "static_qdq_int8"
        except Exception:
            pass

    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QUInt8,
    )
    return int8_onnx_path, "dynamic_int8"


def _create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _benchmark_callable(fn: Any, warmup: int = 10, runs: int = 60) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=float)
    return round(float(np.percentile(arr, 50)), 3), round(float(np.percentile(arr, 95)), 3)


def benchmark_runtimes(
    pytorch_model: nn.Module,
    pytorch_ckpt_path: Path,
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    quantization_mode: str = "static_qdq_int8",
    timing_runs: int = 60,
) -> dict[str, Any]:
    """Compare PyTorch FP32, ONNX FP32, and ONNX INT8 on size, accuracy, parity, and latency."""
    model = pytorch_model.eval().cpu()
    ort_fp32 = _create_ort_session(fp32_onnx_path)
    ort_int8 = _create_ort_session(int8_onnx_path)

    # Batched evaluation for accuracy & numerical parity
    eval_n = min(len(test_images), 2000)
    X_eval = test_images[:eval_n].astype(np.float32)
    y_eval = test_labels[:eval_n].astype(int)

    with torch.no_grad():
        pt_logits = model(torch.from_numpy(X_eval)).numpy()
    fp32_logits = ort_fp32.run(["logits"], {"image": X_eval})[0]
    int8_logits = ort_int8.run(["logits"], {"image": X_eval})[0]

    pt_acc = float((np.argmax(pt_logits, axis=1) == y_eval).mean())
    fp32_acc = float((np.argmax(fp32_logits, axis=1) == y_eval).mean())
    int8_acc = float((np.argmax(int8_logits, axis=1) == y_eval).mean())

    fp32_max_diff = float(np.max(np.abs(pt_logits - fp32_logits)))
    int8_max_diff = float(np.max(np.abs(pt_logits - int8_logits)))

    # Latency benchmarking: single image (bs=1) and mini-batch (bs=32)
    x1_np = X_eval[:1]
    x1_pt = torch.from_numpy(x1_np)
    x32_np = X_eval[: min(32, len(X_eval))]
    x32_pt = torch.from_numpy(x32_np)

    def _pt_bs1() -> None:
        with torch.no_grad():
            model(x1_pt)

    def _pt_bs32() -> None:
        with torch.no_grad():
            model(x32_pt)

    pt_p50_1, pt_p95_1 = _benchmark_callable(_pt_bs1, runs=timing_runs)
    fp32_p50_1, fp32_p95_1 = _benchmark_callable(
        lambda: ort_fp32.run(["logits"], {"image": x1_np}), runs=timing_runs
    )
    int8_p50_1, int8_p95_1 = _benchmark_callable(
        lambda: ort_int8.run(["logits"], {"image": x1_np}), runs=timing_runs
    )

    pt_p50_32, pt_p95_32 = _benchmark_callable(_pt_bs32, runs=max(20, timing_runs // 2))
    fp32_p50_32, fp32_p95_32 = _benchmark_callable(
        lambda: ort_fp32.run(["logits"], {"image": x32_np}), runs=max(20, timing_runs // 2)
    )
    int8_p50_32, int8_p95_32 = _benchmark_callable(
        lambda: ort_int8.run(["logits"], {"image": x32_np}), runs=max(20, timing_runs // 2)
    )

    pt_kb = round(pytorch_ckpt_path.stat().st_size / 1024.0, 1)
    fp32_kb = round(fp32_onnx_path.stat().st_size / 1024.0, 1)
    int8_kb = round(int8_onnx_path.stat().st_size / 1024.0, 1)

    return {
        "eval_samples": eval_n,
        "quantization_mode": quantization_mode,
        "runtimes": [
            {
                "runtime": "PyTorch FP32",
                "file_size_kb": pt_kb,
                "accuracy": round(pt_acc, 4),
                "max_logit_diff_vs_pytorch": 0.0,
                "bs1_p50_ms": pt_p50_1,
                "bs1_p95_ms": pt_p95_1,
                "bs32_p50_ms": pt_p50_32,
                "bs32_p95_ms": pt_p95_32,
            },
            {
                "runtime": "ONNX Runtime FP32",
                "file_size_kb": fp32_kb,
                "accuracy": round(fp32_acc, 4),
                "max_logit_diff_vs_pytorch": round(fp32_max_diff, 6),
                "bs1_p50_ms": fp32_p50_1,
                "bs1_p95_ms": fp32_p95_1,
                "bs32_p50_ms": fp32_p50_32,
                "bs32_p95_ms": fp32_p95_32,
            },
            {
                "runtime": "ONNX Runtime INT8",
                "file_size_kb": int8_kb,
                "accuracy": round(int8_acc, 4),
                "max_logit_diff_vs_pytorch": round(int8_max_diff, 4),
                "bs1_p50_ms": int8_p50_1,
                "bs1_p95_ms": int8_p95_1,
                "bs32_p50_ms": int8_p50_32,
                "bs32_p95_ms": int8_p95_32,
            },
        ],
        "size_reduction_pct_vs_fp32": round((1.0 - int8_kb / max(fp32_kb, 1e-6)) * 100.0, 1),
        "bs1_speedup_onnx_fp32_vs_pytorch": round(pt_p50_1 / max(fp32_p50_1, 1e-6), 2),
        "bs1_speedup_onnx_int8_vs_pytorch": round(pt_p50_1 / max(int8_p50_1, 1e-6), 2),
        "bs32_speedup_onnx_int8_vs_pytorch": round(pt_p50_32 / max(int8_p50_32, 1e-6), 2),
        "accuracy_delta_int8_vs_pytorch": round(int8_acc - pt_acc, 4),
    }


def predict_onnx(onnx_path: Path, input_tensor: np.ndarray) -> np.ndarray:
    """Run single-shot ONNX Runtime inference returning raw logits."""
    sess = _create_ort_session(onnx_path)
    return sess.run(["logits"], {"image": input_tensor.astype(np.float32)})[0]
