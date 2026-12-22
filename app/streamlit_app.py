"""Interactive Streamlit Image Classifier, Grad-CAM Inspector, and ONNX Benchmark UI."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from vision_gradcam.config import (
    ARTIFACTS_DIR,
    FASHION_MNIST_CLASSES,
    FIGURES_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
)
from vision_gradcam.data import preprocess_pil_image
from vision_gradcam.gradcam import GradCAM, render_gradcam_overlay
from vision_gradcam.train import load_checkpoint

st.set_page_config(
    page_title="Vision Grad-CAM & ONNX Inspector",
    layout="wide",
)


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource
def load_models(ckpt_mtime: float):
    _ = ckpt_mtime
    model, temperature, metadata = load_checkpoint(ARTIFACTS_DIR / "champion.pt")
    sessions: dict[str, ort.InferenceSession] = {}
    for key, fname in [("ONNX Runtime FP32", "champion_fp32.onnx"), ("ONNX Runtime INT8", "champion_int8.onnx")]:
        p = ARTIFACTS_DIR / fname
        if p.exists():
            sessions[key] = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    return model, temperature, metadata, sessions


@st.cache_data
def load_json_cached(path_str: str, mtime: float) -> dict | list | None:
    _ = mtime
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    st.title("Vision Grad-CAM & ONNX Quantization Inspector")
    st.caption(
        "PyTorch SE-ResNet · Grad-CAM Visual Saliency · Temperature Scaling Calibration · ONNX FP32 vs INT8"
    )

    ckpt_path = ARTIFACTS_DIR / "champion.pt"
    if not ckpt_path.exists():
        st.error("Model checkpoint not found. Run `vision-dl train` from the project root first.")
        return

    model, temperature, metadata, sessions = load_models(_file_mtime(ckpt_path))
    report = load_json_cached(
        str(REPORTS_DIR / "evaluation_report.json"),
        _file_mtime(REPORTS_DIR / "evaluation_report.json"),
    )
    manifest = load_json_cached(
        str(SAMPLES_DIR / "manifest.json"),
        _file_mtime(SAMPLES_DIR / "manifest.json"),
    )

    tab_live, tab_arch, tab_onnx, tab_gallery = st.tabs(
        [
            "Live Classifier & Grad-CAM",
            "Architecture & Calibration",
            "ONNX FP32 vs INT8 Benchmark",
            "Error Analysis Gallery",
        ]
    )

    with tab_live:
        st.subheader("Interactive Image Classification & Saliency Inspection")
        col_ctrl, col_vis = st.columns([0.95, 1.45], gap="large")

        with col_ctrl:
            source_mode = st.radio(
                "Image Source",
                ["Curated Test Samples", "Upload Image"],
                horizontal=True,
            )

            selected_pil: Image.Image | None = None
            true_label_text: str | None = None

            if source_mode == "Curated Test Samples" and isinstance(manifest, list) and manifest:
                options = [
                    f"{'[ERR] ' if item['is_error'] else ''}{item['true_name']} (test #{item['test_index']}, pred {item['pred_name']} {item['confidence']:.0%})"
                    for item in manifest
                ]
                chosen_idx = st.selectbox(
                    "Select a real Fashion-MNIST test image",
                    range(len(options)),
                    format_func=lambda i: options[i],
                )
                item = manifest[chosen_idx]
                sample_path = SAMPLES_DIR / item["filename"]
                if sample_path.exists():
                    selected_pil = Image.open(sample_path)
                    true_label_text = str(item["true_name"])
            else:
                uploaded = st.file_uploader("Upload PNG or JPG apparel image", type=["png", "jpg", "jpeg"])
                if uploaded is not None:
                    selected_pil = Image.open(uploaded)

            runtime_options = ["PyTorch FP32"] + list(sessions.keys())
            runtime_choice = st.selectbox("Inference Runtime", runtime_options, index=min(1, len(runtime_options) - 1))
            alpha = st.slider("Grad-CAM Overlay Opacity", 0.15, 0.85, 0.50, step=0.05)
            auto_invert = st.checkbox("Auto-invert white backgrounds", value=True)
            target_mode = st.selectbox(
                "Grad-CAM Target Class",
                ["Predicted Class"] + list(FASHION_MNIST_CLASSES),
                index=0,
            )

        with col_vis:
            if selected_pil is None:
                st.info("Select a test sample or upload an image on the left to inspect predictions and Grad-CAM.")
            else:
                tensor, gray_01 = preprocess_pil_image(selected_pil, auto_invert_light_bg=auto_invert)

                t0 = time.perf_counter()
                if runtime_choice == "PyTorch FP32":
                    with torch.no_grad():
                        logits_np = model(tensor).numpy()[0]
                else:
                    logits_np = sessions[runtime_choice].run(
                        ["logits"], {"image": tensor.numpy().astype(np.float32)}
                    )[0][0]
                latency_ms = (time.perf_counter() - t0) * 1000.0

                cal_probs = F.softmax(torch.from_numpy(logits_np).float() / temperature, dim=0).numpy()
                raw_probs = F.softmax(torch.from_numpy(logits_np).float(), dim=0).numpy()
                pred_idx = int(np.argmax(cal_probs))
                pred_name = FASHION_MNIST_CLASSES[pred_idx]

                cam_target = (
                    pred_idx
                    if target_mode == "Predicted Class"
                    else FASHION_MNIST_CLASSES.index(target_mode)
                )
                cam = GradCAM(model)
                try:
                    cam_res = cam.generate(tensor, target_class=cam_target)
                finally:
                    cam.remove_hooks()

                orig_img, heat_img, overlay_img = render_gradcam_overlay(
                    gray_01, cam_res.heatmap, alpha=alpha, output_size=224
                )

                k1, k2, k3, k4 = st.columns([1.25, 1.0, 1.0, 0.95])
                k1.metric("Predicted Class", pred_name)
                k2.metric(
                    "Calibrated Conf.",
                    f"{cal_probs[pred_idx]:.1%}",
                    delta=f"Raw {raw_probs[pred_idx]:.1%}",
                    delta_color="off",
                )
                k3.metric("Latency", f"{latency_ms:.2f} ms")
                k4.metric("True Label", true_label_text if true_label_text else "Uploaded")

                i1, i2, i3 = st.columns(3)
                i1.image(orig_img, caption="Input (28x28 normalized)", use_container_width=True)
                i2.image(heat_img, caption=f"Grad-CAM ({FASHION_MNIST_CLASSES[cam_target]})", use_container_width=True)
                i3.image(overlay_img, caption="Saliency Overlay", use_container_width=True)

                top5 = np.argsort(cal_probs)[::-1][:5]
                prob_df = pd.DataFrame(
                    {
                        "class": [FASHION_MNIST_CLASSES[int(i)] for i in top5],
                        "probability": [float(cal_probs[int(i)]) * 100.0 for i in top5],
                    }
                ).iloc[::-1]
                fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=130)
                bar_colors = ["#1E40AF" if idx == len(prob_df) - 1 else "#93C5FD" for idx in range(len(prob_df))]
                ax.barh(prob_df["class"], prob_df["probability"], color=bar_colors)
                ax.set_xlim(0, 105)
                ax.set_xlabel("Calibrated Probability (%)")
                ax.set_title(f"Top-5 Class Probabilities (Temperature T = {temperature:.2f})")
                for idx, val in enumerate(prob_df["probability"]):
                    ax.text(val + 1.5, idx, f"{val:.1f}%", va="center", fontsize=8.5)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)

    with tab_arch:
        st.subheader("Architecture Ablation & Temperature Scaling Calibration")
        if not isinstance(report, dict):
            st.warning("Run `vision-dl train` to generate evaluation reports.")
        else:
            cal = report["calibration_comparison_test"]["calibrated"]
            uncal = report["calibration_comparison_test"]["uncalibrated"]
            st.caption(
                f"Champion: `{report['champion_architecture']}` · Dataset: {report['dataset']} · "
                f"Learned Temperature T = {report['temperature']:.3f}"
            )
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Test Accuracy", f"{cal['accuracy']:.2%}")
            a2.metric("Calibrated ECE", f"{cal['ece']:.4f}", delta=f"{cal['ece'] - uncal['ece']:+.4f}", delta_color="inverse")
            a3.metric("Calibrated NLL", f"{cal['nll']:.4f}", delta=f"{cal['nll'] - uncal['nll']:+.4f}", delta_color="inverse")
            a4.metric("Brier Score", f"{cal['brier_score']:.4f}")

            st.markdown("#### Architecture Comparison")
            st.dataframe(pd.DataFrame(report["leaderboard"]), hide_index=True, use_container_width=True)

            for fname, cap in [
                ("training_and_calibration.png", "Validation Accuracy/Loss Curves & Test Reliability Diagram"),
                ("confusion_matrix.png", "Row-Normalized Test Confusion Matrix"),
            ]:
                p = FIGURES_DIR / fname
                if p.exists():
                    st.image(str(p), caption=cap, use_container_width=True)

            st.markdown("#### Per-Class Precision / Recall / F1")
            pc_rows = [
                {"class": k, **v} for k, v in report["per_class_metrics"].items()
            ]
            st.dataframe(pd.DataFrame(pc_rows), hide_index=True, use_container_width=True)

    with tab_onnx:
        st.subheader("ONNX FP32 & Static QDQ INT8 Deployment Benchmark")
        if not isinstance(report, dict) or "onnx_benchmark" not in report:
            st.warning("Run `vision-dl train` to generate ONNX benchmark results.")
        else:
            ob = report["onnx_benchmark"]
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("INT8 Size Reduction", f"{ob['size_reduction_pct_vs_fp32']:.1f}%")
            o2.metric("BS=1 Speedup (INT8)", f"{ob['bs1_speedup_onnx_int8_vs_pytorch']:.2f}x")
            o3.metric("BS=32 Speedup (INT8)", f"{ob['bs32_speedup_onnx_int8_vs_pytorch']:.2f}x")
            o4.metric("INT8 Accuracy Delta", f"{ob['accuracy_delta_int8_vs_pytorch']:+.2%}")

            st.dataframe(pd.DataFrame(ob["runtimes"]), hide_index=True, use_container_width=True)
            onnx_fig = FIGURES_DIR / "onnx_quantization_benchmark.png"
            if onnx_fig.exists():
                st.image(str(onnx_fig), caption="Model Size, CPU Latency, and Accuracy Retention", use_container_width=True)

    with tab_gallery:
        st.subheader("Grad-CAM Saliency & Error Analysis Gallery")
        gal_fig = FIGURES_DIR / "gradcam_gallery.png"
        if gal_fig.exists():
            st.image(
                str(gal_fig),
                caption="Top row: Confident correct predictions · Bottom row: Real test-set misclassifications",
                use_container_width=True,
            )
        else:
            st.warning("Run `vision-dl train` to generate the Grad-CAM gallery.")


if __name__ == "__main__":
    main()
