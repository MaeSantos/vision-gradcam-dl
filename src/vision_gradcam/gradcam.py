"""Grad-CAM visual saliency extraction and RGB overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class GradCAMResult:
    """Grad-CAM saliency output for a single image."""

    target_class: int
    logits: np.ndarray
    heatmap: np.ndarray  # (H, W) normalized to [0, 1]


class GradCAM:
    """Hook-based Gradient-weighted Class Activation Mapping (Selvaraju et al., ICCV 2017)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = (
            target_layer
            if target_layer is not None
            else model.get_target_layer()  # type: ignore[operator]
        )
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            self._activations = out.detach()

        def bwd_hook(
            _module: nn.Module,
            _grad_in: tuple[torch.Tensor | None, ...],
            grad_out: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_out[0] is not None:
                self._gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(fwd_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> GradCAMResult:
        """Compute normalized Grad-CAM heatmap upsampled to input spatial resolution."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError("GradCAM.generate expects a single image tensor of shape (1, C, H, W).")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.detach().clone().requires_grad_(True)
        logits = self.model(x)
        cls_idx = int(torch.argmax(logits, dim=1).item()) if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Channel-wise global average pooling of gradients
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        if was_training:
            self.model.train()

        return GradCAMResult(
            target_class=cls_idx,
            logits=logits.detach().cpu().numpy()[0],
            heatmap=cam_np,
        )


def render_gradcam_overlay(
    gray_image_01: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.48,
    output_size: int = 224,
    cmap_name: str = "turbo",
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Render upscaled original grayscale, colored heatmap, and blended RGB overlay PIL images."""
    gray_u8 = np.clip(gray_image_01 * 255.0, 0, 255).astype(np.uint8)
    orig_rgb = Image.fromarray(gray_u8, mode="L").convert("RGB").resize(
        (output_size, output_size), Image.Resampling.NEAREST
    )

    hm_img = Image.fromarray(np.clip(heatmap_01 * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
        (output_size, output_size), Image.Resampling.BILINEAR
    )
    hm_norm = np.asarray(hm_img, dtype=np.float32) / 255.0
    colormap = matplotlib.colormaps[cmap_name]
    hm_rgb_arr = (colormap(hm_norm)[:, :, :3] * 255.0).astype(np.uint8)
    heatmap_rgb = Image.fromarray(hm_rgb_arr, mode="RGB")

    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    blend_arr = np.clip((1.0 - alpha) * orig_arr + alpha * hm_rgb_arr.astype(np.float32), 0, 255).astype(
        np.uint8
    )
    overlay_rgb = Image.fromarray(blend_arr, mode="RGB")
    return orig_rgb, heatmap_rgb, overlay_rgb
