"""End-to-end PyTorch training, architecture ablation, temperature calibration, and ONNX export."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from vision_gradcam.calibration import (
    TemperatureScaler,
    reliability_diagram_bins,
    summarize_multiclass_calibration,
)
from vision_gradcam.config import FASHION_MNIST_CLASSES, NORM_MEAN, NORM_STD, TrainConfig
from vision_gradcam.data import load_fashion_mnist
from vision_gradcam.export_onnx import benchmark_runtimes, export_to_onnx_fp32, quantize_onnx_int8
from vision_gradcam.gradcam import GradCAM
from vision_gradcam.models import build_model, count_parameters
from vision_gradcam.reporting import (
    plot_confusion_matrix,
    plot_gradcam_gallery,
    plot_onnx_benchmark,
    plot_training_and_calibration,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_images: list[np.ndarray] = []
    for x, y in loader:
        logits = model(x.to(device)).cpu().numpy()
        all_logits.append(logits)
        all_labels.append(y.numpy())
        all_images.append(x.numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_images, axis=0),
    )


def _train_single_model(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> tuple[nn.Module, list[dict[str, float]], float]:
    _set_seed(config.seed)
    model = build_model(arch, num_classes=len(FASHION_MNIST_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] = {}
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            seen += len(y)
        scheduler.step()

        val_logits, val_labels, _ = _collect_logits(model, val_loader, device)
        val_loss = float(
            F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(val_labels).long()).item()
        )
        val_acc = float((np.argmax(val_logits, axis=1) == val_labels).mean())

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(seen, 1), 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        print(
            f"[{arch}] epoch {epoch}/{config.epochs} | "
            f"train_loss={history[-1]['train_loss']:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}",
            flush=True,
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model.cpu(), history, best_val_acc


def _denorm_to_01(norm_img: np.ndarray) -> np.ndarray:
    return np.clip(norm_img.squeeze() * NORM_STD + NORM_MEAN, 0.0, 1.0)


def _export_sample_gallery(
    model: nn.Module,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    cal_probs: np.ndarray,
    samples_dir: Path,
) -> list[dict[str, Any]]:
    """Save 12 curated test PNGs (1 per class + 2 misclassifications) and compute Grad-CAM gallery."""
    preds = np.argmax(cal_probs, axis=1)
    confs = np.max(cal_probs, axis=1)

    correct_indices: list[int] = []
    for cls_idx in range(len(FASHION_MNIST_CLASSES)):
        matches = np.where((test_labels == cls_idx) & (preds == cls_idx))[0]
        if len(matches) > 0:
            best = matches[int(np.argmax(confs[matches]))]
            correct_indices.append(int(best))

    wrong_indices = np.where(preds != test_labels)[0]
    if len(wrong_indices) > 0:
        wrong_order = wrong_indices[np.argsort(confs[wrong_indices])[::-1]]
        chosen_wrong = [int(i) for i in wrong_order[:4]]
    else:
        chosen_wrong = []

    # Save sample PNGs for the Streamlit app (10 class exemplars + 4 real error cases)
    samples_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for idx in correct_indices + chosen_wrong:
        gray_01 = _denorm_to_01(test_images[idx])
        is_err = int(preds[idx]) != int(test_labels[idx])
        tag = "error" if is_err else "sample"
        filename = f"{tag}_{idx:04d}_{FASHION_MNIST_CLASSES[int(test_labels[idx])].lower().replace('/', '_').replace(' ', '_')}.png"
        Image.fromarray(np.clip(gray_01 * 255.0, 0, 255).astype(np.uint8), mode="L").save(
            samples_dir / filename
        )
        manifest.append(
            {
                "filename": filename,
                "test_index": idx,
                "true_label": int(test_labels[idx]),
                "true_name": FASHION_MNIST_CLASSES[int(test_labels[idx])],
                "pred_label": int(preds[idx]),
                "pred_name": FASHION_MNIST_CLASSES[int(preds[idx])],
                "confidence": round(float(confs[idx]), 4),
                "is_error": is_err,
            }
        )
    (samples_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Compute Grad-CAM for 4 diverse correct predictions + 4 real misclassifications
    selected_gallery = correct_indices[:4] + chosen_wrong[:4]
    cam = GradCAM(model)
    gallery_items: list[dict[str, Any]] = []
    try:
        for idx in selected_gallery:
            tensor = torch.from_numpy(test_images[idx : idx + 1]).float()
            res = cam.generate(tensor, target_class=int(preds[idx]))
            gallery_items.append(
                {
                    "test_index": idx,
                    "gray_01": _denorm_to_01(test_images[idx]),
                    "heatmap": res.heatmap,
                    "true_label": int(test_labels[idx]),
                    "true_name": FASHION_MNIST_CLASSES[int(test_labels[idx])],
                    "pred_label": int(preds[idx]),
                    "pred_name": FASHION_MNIST_CLASSES[int(preds[idx])],
                    "confidence": float(confs[idx]),
                }
            )
    finally:
        cam.remove_hooks()
    return gallery_items


def run_training_pipeline(
    config: TrainConfig = TrainConfig(),
    architectures: tuple[str, ...] = ("baseline_cnn", "se_resnet"),
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Train architectures, select champion, calibrate, export ONNX FP32/INT8, and write reports."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_fashion_mnist(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        val_fraction=config.val_fraction,
        seed=config.seed,
        num_workers=config.num_workers,
        max_train_samples=config.max_train_samples,
        max_test_samples=config.max_test_samples,
    )

    histories: dict[str, list[dict[str, float]]] = {}
    trained_models: dict[str, nn.Module] = {}
    leaderboard: list[dict[str, Any]] = []

    for arch in architectures:
        model, hist, best_val_acc = _train_single_model(
            arch=arch,
            train_loader=data.train_loader,
            val_loader=data.val_loader,
            config=config,
            device=device,
        )
        histories[arch] = hist
        trained_models[arch] = model

        val_logits, val_labels, _ = _collect_logits(model, data.val_loader, torch.device("cpu"))
        scaler = TemperatureScaler()
        temp = scaler.fit(torch.from_numpy(val_logits), torch.from_numpy(val_labels))

        test_logits, test_labels, _ = _collect_logits(model, data.test_loader, torch.device("cpu"))
        uncal = summarize_multiclass_calibration(test_logits, test_labels, temperature=1.0)
        cal = summarize_multiclass_calibration(test_logits, test_labels, temperature=temp)
        macro_f1 = float(f1_score(test_labels, np.argmax(test_logits, axis=1), average="macro"))

        leaderboard.append(
            {
                "architecture": arch,
                "parameters": count_parameters(model),
                "best_val_accuracy": round(best_val_acc, 4),
                "test_accuracy": cal.accuracy,
                "macro_f1": round(macro_f1, 4),
                "temperature": round(temp, 4),
                "uncal_ece": uncal.ece,
                "cal_ece": cal.ece,
                "uncal_nll": uncal.nll,
                "cal_nll": cal.nll,
                "brier_score": cal.brier_score,
            }
        )

    leaderboard.sort(key=lambda r: r["best_val_accuracy"], reverse=True)
    champion_arch = str(leaderboard[0]["architecture"])
    champion_model = trained_models[champion_arch]

    # Fit champion temperature on validation set & evaluate on official test set
    val_logits, val_labels, val_images = _collect_logits(champion_model, data.val_loader, torch.device("cpu"))
    scaler = TemperatureScaler()
    champion_temp = scaler.fit(torch.from_numpy(val_logits), torch.from_numpy(val_labels))

    test_logits, test_labels, test_images = _collect_logits(
        champion_model, data.test_loader, torch.device("cpu")
    )
    uncal_probs = F.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    cal_probs = F.softmax(torch.from_numpy(test_logits) / champion_temp, dim=1).numpy()

    uncal_summary = summarize_multiclass_calibration(test_logits, test_labels, temperature=1.0)
    cal_summary = summarize_multiclass_calibration(test_logits, test_labels, temperature=champion_temp)
    uncal_bins = reliability_diagram_bins(uncal_probs, test_labels, n_bins=10)
    cal_bins = reliability_diagram_bins(cal_probs, test_labels, n_bins=10)

    preds = np.argmax(cal_probs, axis=1)
    cm_mat = confusion_matrix(test_labels, preds, labels=list(range(len(FASHION_MNIST_CLASSES))))
    per_class = classification_report(
        test_labels,
        preds,
        labels=list(range(len(FASHION_MNIST_CLASSES))),
        target_names=list(FASHION_MNIST_CLASSES),
        output_dict=True,
        zero_division=0,
    )

    # Save PyTorch checkpoint
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.artifact_dir / "champion.pt"
    torch.save(
        {
            "architecture": champion_arch,
            "state_dict": champion_model.state_dict(),
            "temperature": champion_temp,
            "classes": list(FASHION_MNIST_CLASSES),
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "test_metrics": asdict(cal_summary),
        },
        ckpt_path,
    )

    # Export ONNX FP32 + Static QDQ INT8 and run latency/size/parity benchmark
    fp32_onnx = export_to_onnx_fp32(champion_model, config.artifact_dir / "champion_fp32.onnx")
    cal_sample_images = val_images[: min(256, len(val_images))]
    int8_onnx, quant_mode = quantize_onnx_int8(
        fp32_onnx_path=fp32_onnx,
        int8_onnx_path=config.artifact_dir / "champion_int8.onnx",
        calibration_samples=cal_sample_images,
    )
    onnx_bench = benchmark_runtimes(
        pytorch_model=champion_model,
        pytorch_ckpt_path=ckpt_path,
        fp32_onnx_path=fp32_onnx,
        int8_onnx_path=int8_onnx,
        test_images=test_images,
        test_labels=test_labels,
        quantization_mode=quant_mode,
    )

    # Save curated sample images & generate Grad-CAM gallery
    gallery_items = _export_sample_gallery(
        model=champion_model,
        test_images=test_images,
        test_labels=test_labels,
        cal_probs=cal_probs,
        samples_dir=config.samples_dir,
    )

    if generate_plots:
        plot_training_and_calibration(
            histories=histories,
            uncal_bins=uncal_bins,
            cal_bins=cal_bins,
            temperature=champion_temp,
            output_path=config.figures_dir / "training_and_calibration.png",
        )
        plot_confusion_matrix(cm_mat, config.figures_dir / "confusion_matrix.png")
        plot_gradcam_gallery(gallery_items, config.figures_dir / "gradcam_gallery.png")
        plot_onnx_benchmark(onnx_bench, config.figures_dir / "onnx_quantization_benchmark.png")

    report: dict[str, Any] = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset": "Fashion-MNIST",
        "device_trained": str(device),
        "epochs": config.epochs,
        "champion_architecture": champion_arch,
        "temperature": round(champion_temp, 4),
        "leaderboard": leaderboard,
        "calibration_comparison_test": {
            "uncalibrated": asdict(uncal_summary),
            "calibrated": asdict(cal_summary),
        },
        "per_class_metrics": {
            cls_name: {
                "precision": round(float(per_class[cls_name]["precision"]), 4),
                "recall": round(float(per_class[cls_name]["recall"]), 4),
                "f1": round(float(per_class[cls_name]["f1-score"]), 4),
                "support": int(per_class[cls_name]["support"]),
            }
            for cls_name in FASHION_MNIST_CLASSES
        },
        "onnx_benchmark": onnx_bench,
        "histories": histories,
    }

    report_path = config.reports_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_checkpoint(ckpt_path: Path | None = None) -> tuple[nn.Module, float, dict[str, Any]]:
    """Load trained PyTorch checkpoint returning (model, temperature, metadata)."""
    path = ckpt_path if ckpt_path is not None else (TrainConfig().artifact_dir / "champion.pt")
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {path}. Run `vision-dl train` first."
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(str(payload["architecture"]), num_classes=len(payload["classes"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, float(payload["temperature"]), payload
