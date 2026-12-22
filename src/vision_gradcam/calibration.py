"""Post-hoc temperature scaling calibration and multiclass calibration metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class MulticlassCalibrationSummary:
    """Quantitative multiclass probability calibration diagnostics."""

    accuracy: float
    nll: float
    brier_score: float
    ece: float
    mean_confidence: float


class TemperatureScaler(nn.Module):
    """Single-parameter temperature scaling (Guo et al., ICML 2017)."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.tensor([float(np.log(max(initial_temperature, 1e-3)))], dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(0.05, 10.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(0.05, 10.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 80) -> float:
        """Fit temperature T to globally minimize Negative Log-Likelihood on validation logits."""
        logits = val_logits.detach().float()
        labels = val_labels.detach().long()

        def nll_for_log_t(log_t: float) -> float:
            temp = float(np.exp(log_t))
            with torch.no_grad():
                return float(F.cross_entropy(logits / temp, labels).item())

        res = minimize_scalar(
            nll_for_log_t,
            bounds=(float(np.log(0.05)), float(np.log(10.0))),
            method="bounded",
            options={"maxiter": max_iter},
        )
        with torch.no_grad():
            self.log_temperature.fill_(float(res.x))
        return self.temperature


def multiclass_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE) over confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        mask = (
            (confidences >= low) & (confidences <= high)
            if idx == n_bins - 1
            else (confidences >= low) & (confidences < high)
        )
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def multiclass_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error across class probability vectors)."""
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes, dtype=float)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def summarize_multiclass_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> MulticlassCalibrationSummary:
    """Compute accuracy, NLL, Brier score, and ECE from logits and optional temperature."""
    t_logits = torch.from_numpy(np.asarray(logits, dtype=np.float32)) / max(float(temperature), 1e-4)
    t_labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    nll = float(F.cross_entropy(t_logits, t_labels).item())
    probs = F.softmax(t_logits, dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    acc = float((preds == labels).mean())
    return MulticlassCalibrationSummary(
        accuracy=round(acc, 4),
        nll=round(nll, 4),
        brier_score=round(multiclass_brier(probs, labels), 4),
        ece=round(multiclass_ece(probs, labels, n_bins=n_bins), 4),
        mean_confidence=round(float(np.max(probs, axis=1).mean()), 4),
    )


def reliability_diagram_bins(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute reliability diagram bin statistics for top-label confidence."""
    confidences = np.max(probs, axis=1)
    accuracies = (np.argmax(probs, axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        low, high = edges[idx], edges[idx + 1]
        mask = (
            (confidences >= low) & (confidences <= high)
            if idx == n_bins - 1
            else (confidences >= low) & (confidences < high)
        )
        count = int(mask.sum())
        if count > 0:
            rows.append(
                {
                    "bin": idx + 1,
                    "count": count,
                    "mean_confidence": round(float(confidences[mask].mean()), 4),
                    "observed_accuracy": round(float(accuracies[mask].mean()), 4),
                }
            )
    return rows
