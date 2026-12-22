"""Unit tests for temperature scaling calibration and ONNX FP32/INT8 export parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vision_gradcam.calibration import TemperatureScaler, summarize_multiclass_calibration
from vision_gradcam.export_onnx import benchmark_runtimes, export_to_onnx_fp32, quantize_onnx_int8
from vision_gradcam.models import build_model


def test_temperature_scaling_reduces_overconfidence_nll() -> None:
    rng = np.random.default_rng(42)
    n, c = 600, 10
    true_labels = rng.integers(0, c, size=n)
    # Construct deliberately overconfident logits (scaled by 3.5x)
    logits = rng.normal(0.0, 0.8, size=(n, c))
    logits[np.arange(n), true_labels] += 1.6
    overconfident_logits = logits * 3.5

    before = summarize_multiclass_calibration(overconfident_logits, true_labels, temperature=1.0)
    scaler = TemperatureScaler()
    t_opt = scaler.fit(
        torch.from_numpy(overconfident_logits).float(),
        torch.from_numpy(true_labels).long(),
    )
    after = summarize_multiclass_calibration(overconfident_logits, true_labels, temperature=t_opt)

    assert t_opt > 1.0
    assert after.nll < before.nll
    assert after.ece < before.ece
    assert after.accuracy == before.accuracy


def test_onnx_fp32_and_int8_export_and_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = build_model("baseline_cnn", num_classes=10).eval()

    ckpt_path = tmp_path / "champion.pt"
    torch.save({"architecture": "baseline_cnn", "state_dict": model.state_dict()}, ckpt_path)

    fp32_path = export_to_onnx_fp32(model, tmp_path / "model_fp32.onnx")
    assert fp32_path.exists()

    rng = np.random.default_rng(42)
    cal_imgs = rng.normal(0.0, 1.0, size=(32, 1, 28, 28)).astype(np.float32)
    int8_path, quant_mode = quantize_onnx_int8(
        fp32_onnx_path=fp32_path,
        int8_onnx_path=tmp_path / "model_int8.onnx",
        calibration_samples=cal_imgs,
    )
    assert int8_path.exists()
    assert quant_mode in {"static_qdq_int8", "dynamic_int8"}

    test_imgs = rng.normal(0.0, 1.0, size=(40, 1, 28, 28)).astype(np.float32)
    test_labels = rng.integers(0, 10, size=40)
    bench = benchmark_runtimes(
        pytorch_model=model,
        pytorch_ckpt_path=ckpt_path,
        fp32_onnx_path=fp32_path,
        int8_onnx_path=int8_path,
        test_images=test_imgs,
        test_labels=test_labels,
        quantization_mode=quant_mode,
        timing_runs=10,
    )

    fp32_row = bench["runtimes"][1]
    assert fp32_row["max_logit_diff_vs_pytorch"] < 1e-4
    assert len(bench["runtimes"]) == 3
