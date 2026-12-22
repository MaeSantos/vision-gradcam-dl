"""Command-line interface for training, ONNX export, and serving vision-gradcam-dl."""

from __future__ import annotations

import argparse
from pathlib import Path

from vision_gradcam.config import TrainConfig
from vision_gradcam.train import run_training_pipeline


def _cmd_train(args: argparse.Namespace) -> None:
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        seed=args.seed,
        artifact_dir=Path(args.artifact_dir),
        reports_dir=Path(args.reports_dir),
        figures_dir=Path(args.reports_dir) / "figures",
    )
    report = run_training_pipeline(
        config=cfg,
        architectures=tuple(args.architectures),
        generate_plots=not args.no_plots,
    )

    print(f"\nChampion Architecture : {report['champion_architecture']} (T={report['temperature']:.4f})")
    cal = report["calibration_comparison_test"]["calibrated"]
    uncal = report["calibration_comparison_test"]["uncalibrated"]
    print(
        f"Test Accuracy         : {cal['accuracy']:.2%} | "
        f"ECE: {uncal['ece']:.4f} -> {cal['ece']:.4f} | "
        f"NLL: {uncal['nll']:.4f} -> {cal['nll']:.4f}"
    )
    print("\nArchitecture Ablation Leaderboard:")
    for row in report["leaderboard"]:
        print(
            f"  - {row['architecture']:<14} params={row['parameters']:>7,} | "
            f"val_acc={row['best_val_accuracy']:.4f} | test_acc={row['test_accuracy']:.4f} | "
            f"macro_f1={row['macro_f1']:.4f} | cal_ece={row['cal_ece']:.4f}"
        )

    onnx_b = report["onnx_benchmark"]
    print(f"\nONNX Deployment Benchmark ({onnx_b['quantization_mode']}):")
    for rt in onnx_b["runtimes"]:
        print(
            f"  - {rt['runtime']:<18} size={rt['file_size_kb']:>6.1f} KB | "
            f"acc={rt['accuracy']:.4f} | bs1_p50={rt['bs1_p50_ms']:>5.2f} ms | "
            f"bs32_p50={rt['bs32_p50_ms']:>6.2f} ms"
        )
    print(
        f"  INT8 size reduction: {onnx_b['size_reduction_pct_vs_fp32']:.1f}% | "
        f"bs1 speedup vs PyTorch: {onnx_b['bs1_speedup_onnx_int8_vs_pytorch']:.2f}x | "
        f"bs32 speedup: {onnx_b['bs32_speedup_onnx_int8_vs_pytorch']:.2f}x"
    )


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("vision_gradcam.api:app", host=args.host, port=args.port, reload=args.reload)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="vision-dl",
        description="PyTorch Vision Grad-CAM & ONNX Optimization CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train CNN architectures, calibrate, and export ONNX.")
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=2e-3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--max-train-samples", type=int, default=None)
    p_train.add_argument("--max-test-samples", type=int, default=None)
    p_train.add_argument(
        "--architectures",
        nargs="+",
        default=["baseline_cnn", "se_resnet"],
        choices=["baseline_cnn", "se_resnet"],
    )
    p_train.add_argument("--artifact-dir", type=str, default=str(TrainConfig().artifact_dir))
    p_train.add_argument("--reports-dir", type=str, default=str(TrainConfig().reports_dir))
    p_train.add_argument("--no-plots", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_serve = sub.add_parser("serve", help="Start the FastAPI vision scoring server.")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
