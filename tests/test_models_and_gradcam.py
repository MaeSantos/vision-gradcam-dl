"""Unit tests for CNN architectures, preprocessing, and Grad-CAM hooks."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from vision_gradcam.data import preprocess_pil_image
from vision_gradcam.gradcam import GradCAM, render_gradcam_overlay
from vision_gradcam.models import build_model, count_parameters


@pytest.mark.parametrize("arch", ["baseline_cnn", "se_resnet"])
def test_models_forward_shape_and_gradcam(arch: str) -> None:
    model = build_model(arch, num_classes=10)
    assert count_parameters(model) > 10_000

    x = torch.randn(2, 1, 28, 28)
    logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()

    cam = GradCAM(model)
    try:
        res = cam.generate(x[:1])
    finally:
        cam.remove_hooks()

    assert res.heatmap.shape == (28, 28)
    assert 0.0 <= float(res.heatmap.min()) <= float(res.heatmap.max()) <= 1.0
    assert 0 <= res.target_class < 10

    orig, heat, overlay = render_gradcam_overlay(np.ones((28, 28), dtype=np.float32) * 0.5, res.heatmap)
    assert orig.size == (224, 224)
    assert heat.size == (224, 224)
    assert overlay.size == (224, 224)


def test_preprocess_pil_inverts_white_background() -> None:
    # White background with a dark square in the center
    arr = np.full((64, 64, 3), 255, dtype=np.uint8)
    arr[20:44, 20:44] = 20
    img = Image.fromarray(arr, mode="RGB")

    tensor, gray_01 = preprocess_pil_image(img, auto_invert_light_bg=True)
    assert tensor.shape == (1, 1, 28, 28)
    assert gray_01.shape == (28, 28)
    # After auto-inversion, border should be dark (<0.2) and center bright (>0.7)
    assert float(gray_01[0, 0]) < 0.2
    assert float(gray_01[14, 14]) > 0.7


def test_build_model_rejects_unknown_arch() -> None:
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_model("unknown_net")
