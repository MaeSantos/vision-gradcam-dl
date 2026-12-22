"""FastAPI image classification service with PyTorch/ONNX runtimes and Grad-CAM overlays."""

from __future__ import annotations

import base64
import io
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel

from vision_gradcam.config import ARTIFACTS_DIR, FASHION_MNIST_CLASSES
from vision_gradcam.data import preprocess_pil_image
from vision_gradcam.gradcam import GradCAM, render_gradcam_overlay
from vision_gradcam.train import load_checkpoint


class ClassProbability(BaseModel):
    label: str
    probability: float


class PredictionResponse(BaseModel):
    architecture: str
    runtime: str
    predicted_class: str
    confidence: float
    temperature: float
    inference_ms: float
    top_k: list[ClassProbability]
    gradcam_overlay_base64: str | None = None


@lru_cache(maxsize=1)
def _load_serving_assets() -> dict[str, Any]:
    artifact_dir = Path(os.getenv("VISION_DL_ARTIFACT_DIR", str(ARTIFACTS_DIR)))
    ckpt_path = artifact_dir / "champion.pt"
    model, temperature, metadata = load_checkpoint(ckpt_path)

    sessions: dict[str, ort.InferenceSession] = {}
    for key, fname in [("onnx_fp32", "champion_fp32.onnx"), ("onnx_int8", "champion_int8.onnx")]:
        onnx_path = artifact_dir / fname
        if onnx_path.exists():
            sessions[key] = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    return {
        "model": model,
        "temperature": temperature,
        "metadata": metadata,
        "sessions": sessions,
    }


def clear_model_cache() -> None:
    """Clear cached PyTorch and ONNX sessions (useful in tests)."""
    _load_serving_assets.cache_clear()


app = FastAPI(
    title="Vision Grad-CAM & ONNX Classification API",
    version="0.1.0",
    description=(
        "Image classification API backed by PyTorch and ONNX Runtime (FP32/INT8) "
        "with temperature-scaled probabilities and Grad-CAM saliency overlays."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return champion architecture, calibration temperature, test metrics, and loaded runtimes."""
    try:
        assets = _load_serving_assets()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    meta = assets["metadata"]
    return {
        "architecture": meta["architecture"],
        "temperature": round(float(assets["temperature"]), 4),
        "classes": meta["classes"],
        "trained_at_utc": meta.get("trained_at_utc"),
        "test_metrics": meta.get("test_metrics"),
        "available_runtimes": ["pytorch"] + sorted(assets["sessions"].keys()),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    runtime: Literal["pytorch", "onnx_fp32", "onnx_int8"] = Query(default="onnx_fp32"),
    include_gradcam: bool = Query(default=True),
    top_k: int = Query(default=5, ge=1, le=10),
) -> PredictionResponse:
    """Classify an uploaded image with temperature-calibrated probabilities and optional Grad-CAM."""
    try:
        assets = _load_serving_assets()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc

    tensor, gray_01 = preprocess_pil_image(pil_img)
    model = assets["model"]
    temperature = float(assets["temperature"])
    classes = assets["metadata"].get("classes", list(FASHION_MNIST_CLASSES))

    t0 = time.perf_counter()
    if runtime == "pytorch" or runtime not in assets["sessions"]:
        effective_runtime = "pytorch"
        with torch.no_grad():
            logits_np = model(tensor).numpy()[0]
    else:
        effective_runtime = runtime
        sess: ort.InferenceSession = assets["sessions"][runtime]
        logits_np = sess.run(["logits"], {"image": tensor.numpy().astype(np.float32)})[0][0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    probs = F.softmax(torch.from_numpy(logits_np).float() / temperature, dim=0).numpy()
    order = np.argsort(probs)[::-1]
    pred_idx = int(order[0])

    overlay_b64: str | None = None
    if include_gradcam:
        cam = GradCAM(model)
        try:
            cam_res = cam.generate(tensor, target_class=pred_idx)
        finally:
            cam.remove_hooks()
        _, _, overlay_img = render_gradcam_overlay(gray_01, cam_res.heatmap, alpha=0.48, output_size=224)
        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")
        overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return PredictionResponse(
        architecture=str(assets["metadata"]["architecture"]),
        runtime=effective_runtime,
        predicted_class=str(classes[pred_idx]),
        confidence=round(float(probs[pred_idx]), 4),
        temperature=round(temperature, 4),
        inference_ms=round(elapsed_ms, 3),
        top_k=[
            ClassProbability(label=str(classes[int(idx)]), probability=round(float(probs[int(idx)]), 4))
            for idx in order[:top_k]
        ],
        gradcam_overlay_base64=overlay_b64,
    )
