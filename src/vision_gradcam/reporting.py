"""Evaluation plots for architecture ablation, calibration, Grad-CAM, and ONNX quantization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from vision_gradcam.config import FASHION_MNIST_CLASSES
from vision_gradcam.gradcam import render_gradcam_overlay

PRIMARY = "#1E40AF"
ACCENT = "#0F766E"
WARN = "#D97706"
DANGER = "#DC2626"
MUTED = "#64748B"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def plot_training_and_calibration(
    histories: dict[str, list[dict[str, float]]],
    uncal_bins: list[dict[str, float | int]],
    cal_bins: list[dict[str, float | int]],
    temperature: float,
    output_path: Path,
) -> Path:
    """Plot validation accuracy/loss ablation curves alongside temperature-scaling reliability diagram."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    palette = {"se_resnet": PRIMARY, "baseline_cnn": WARN}
    for name, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        val_acc = [h["val_acc"] * 100.0 for h in hist]
        val_loss = [h["val_loss"] for h in hist]
        color = palette.get(name, ACCENT)
        axes[0].plot(epochs, val_acc, marker="o", markersize=4, lw=2.2, color=color, label=name)
        axes[1].plot(epochs, val_loss, marker="o", markersize=4, lw=2.2, color=color, label=name)

    axes[0].set_title("Validation Accuracy by Architecture")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].legend(loc="lower right", frameon=True)

    axes[1].set_title("Validation Loss by Architecture")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend(loc="upper right", frameon=True)

    # Reliability diagram
    ax = axes[2]
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, lw=1.2, label="Perfect Calibration")
    if uncal_bins:
        ax.plot(
            [b["mean_confidence"] for b in uncal_bins],
            [b["observed_accuracy"] for b in uncal_bins],
            marker="s",
            color=WARN,
            lw=1.8,
            label="Uncalibrated (T=1.00)",
        )
    if cal_bins:
        ax.plot(
            [b["mean_confidence"] for b in cal_bins],
            [b["observed_accuracy"] for b in cal_bins],
            marker="o",
            color=PRIMARY,
            lw=2.2,
            label=f"Temp Scaled (T={temperature:.2f})",
        )
    ax.set_title("Test Reliability Diagram")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Observed Accuracy")
    ax.legend(loc="upper left", frameon=True, fontsize=8.2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(cm_matrix: np.ndarray, output_path: Path) -> Path:
    """Plot row-normalized Fashion-MNIST confusion matrix."""
    _apply_style()
    row_sums = np.maximum(cm_matrix.sum(axis=1, keepdims=True), 1)
    norm_cm = cm_matrix / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=160)
    sns.heatmap(
        norm_cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=FASHION_MNIST_CLASSES,
        yticklabels=FASHION_MNIST_CLASSES,
        cbar_kws={"label": "Row Recall (%)"},
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.grid(False)
    ax.set_title("Champion Model — Test Confusion Matrix (Row-Normalized %)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_gradcam_gallery(
    gallery_items: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render 2x4 gallery of Grad-CAM overlays (4 correct predictions + 4 real errors)."""
    _apply_style()
    n = min(len(gallery_items), 8)
    cols = 4
    rows = 2 if n > 4 else 1
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 4.1 * rows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        item = gallery_items[idx]
        _, _, overlay = render_gradcam_overlay(
            gray_image_01=item["gray_01"],
            heatmap_01=item["heatmap"],
            alpha=0.50,
            output_size=196,
        )
        ax.imshow(overlay)
        ax.axis("off")
        is_correct = item["true_label"] == item["pred_label"]
        title_color = ACCENT if is_correct else DANGER
        status = "OK" if is_correct else "ERR"
        ax.set_title(
            f"[{status}] Pred: {item['pred_name']} ({item['confidence']:.0%})\nTrue: {item['true_name']}",
            fontsize=9.2,
            color=title_color,
            fontweight="bold",
            pad=8,
        )

    fig.suptitle(
        "Grad-CAM Saliency Gallery — Top Row: Correct Predictions · Bottom Row: Error Analysis",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, hspace=0.34, wspace=0.14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_onnx_benchmark(onnx_report: dict[str, Any], output_path: Path) -> Path:
    """Plot 3-panel comparison: Model Size (KB), CPU Latency (bs=1 & bs=32), and Test Accuracy."""
    _apply_style()
    runtimes = onnx_report["runtimes"]
    names = [r["runtime"] for r in runtimes]
    sizes = [r["file_size_kb"] for r in runtimes]
    bs1 = [r["bs1_p50_ms"] for r in runtimes]
    bs32 = [r["bs32_p50_ms"] for r in runtimes]
    accs = [r["accuracy"] * 100.0 for r in runtimes]
    colors = [MUTED, PRIMARY, ACCENT]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)

    bars0 = axes[0].bar(names, sizes, color=colors, width=0.55)
    axes[0].set_title("Model Footprint (KB)")
    axes[0].set_ylabel("File Size (KB)")
    for b, val in zip(bars0, sizes, strict=False):
        axes[0].text(b.get_x() + b.get_width() / 2, val + max(sizes) * 0.02, f"{val:.0f} KB", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, max(sizes) * 1.18)

    x = np.arange(len(names))
    w = 0.34
    b1 = axes[1].bar(x - w / 2, bs1, width=w, color=PRIMARY, label="Batch=1 p50")
    b2 = axes[1].bar(x + w / 2, bs32, width=w, color=ACCENT, label="Batch=32 p50")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_title("CPU Inference Latency (Lower is Better)")
    axes[1].set_ylabel("Latency p50 (ms)")
    axes[1].legend(loc="upper right", fontsize=8.0)
    for b, val in zip(b1, bs1, strict=False):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(bs32) * 0.015, f"{val:.2f}", ha="center", fontsize=7.8)
    for b, val in zip(b2, bs32, strict=False):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(bs32) * 0.015, f"{val:.1f}", ha="center", fontsize=7.8)
    axes[1].set_ylim(0, max(bs32) * 1.18)

    bars2 = axes[2].bar(names, accs, color=colors, width=0.55)
    axes[2].set_title("Test Accuracy Retention (%)")
    axes[2].set_ylabel("Accuracy (%)")
    low_y = max(0.0, min(accs) - 3.0)
    axes[2].set_ylim(low_y, min(100.0, max(accs) + 1.8))
    for b, val in zip(bars2, accs, strict=False):
        axes[2].text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", fontsize=8.5)

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8.0)

    fig.suptitle(
        f"Deployment Optimization: PyTorch FP32 vs ONNX FP32 vs ONNX INT8 ({onnx_report['quantization_mode']})",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
