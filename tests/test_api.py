"""Integration tests for FastAPI image upload inference and Grad-CAM responses."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from vision_gradcam.api import app, clear_model_cache
from vision_gradcam.config import FASHION_MNIST_CLASSES
from vision_gradcam.export_onnx import export_to_onnx_fp32, quantize_onnx_int8
from vision_gradcam.models import build_model


def test_fastapi_endpoints_with_pytorch_and_onnx(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    model = build_model("se_resnet", num_classes=10).eval()
    ckpt_path = tmp_path / "champion.pt"
    torch.save(
        {
            "architecture": "se_resnet",
            "state_dict": model.state_dict(),
            "temperature": 1.15,
            "classes": list(FASHION_MNIST_CLASSES),
            "trained_at_utc": "2026-12-22T00:00:00+00:00",
            "test_metrics": {"accuracy": 0.92},
        },
        ckpt_path,
    )
    fp32_onnx = export_to_onnx_fp32(model, tmp_path / "champion_fp32.onnx")
    cal_imgs = np.random.default_rng(1).normal(size=(24, 1, 28, 28)).astype(np.float32)
    quantize_onnx_int8(fp32_onnx, tmp_path / "champion_int8.onnx", calibration_samples=cal_imgs)

    monkeypatch.setenv("VISION_DL_ARTIFACT_DIR", str(tmp_path))
    clear_model_cache()
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["architecture"] == "se_resnet"
    assert set(info.json()["available_runtimes"]) == {"pytorch", "onnx_fp32", "onnx_int8"}

    # Upload an in-memory PNG image
    img = Image.fromarray(np.full((28, 28), 120, dtype=np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    for rt in ("pytorch", "onnx_fp32", "onnx_int8"):
        resp = client.post(
            f"/predict?runtime={rt}&include_gradcam=true&top_k=5",
            files={"file": ("sample.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["runtime"] == rt
        assert data["predicted_class"] in FASHION_MNIST_CLASSES
        assert 0.0 < data["confidence"] <= 1.0
        assert len(data["top_k"]) == 5
        assert data["gradcam_overlay_base64"] is not None
        decoded = base64.b64decode(data["gradcam_overlay_base64"])
        assert Image.open(io.BytesIO(decoded)).size == (224, 224)

    clear_model_cache()
