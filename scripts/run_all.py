#!/usr/bin/env python
"""
One-click launcher for CSDD detection + segmentation pipelines.

Default behavior:
- Run detection pipeline first
- Then run segmentation pipeline
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-click run for CSDD detection and segmentation tasks.")
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["all", "det", "seg"],
        help="Task scope: all (default), det (only detection), seg (only segmentation).",
    )
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable path.")
    parser.add_argument("--device", type=str, default="cpu", help="Device passed to both scripts, e.g. cpu or cuda.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"), help="Root output directory.")

    # Detection arguments
    parser.add_argument("--det-data-root", type=Path, default=Path("data/CSDD_det/CSDD_det"))
    parser.add_argument("--det-model", type=str, default="yolo11n.pt")
    parser.add_argument("--det-epochs", type=int, default=120)
    parser.add_argument("--det-imgsz", type=int, default=768)
    parser.add_argument("--det-batch", type=int, default=16)
    parser.add_argument("--det-workers", type=int, default=0)
    parser.add_argument("--det-class-names", type=str, default="")
    parser.add_argument("--det-subset-size", type=int, default=0)
    parser.add_argument("--det-seed", type=int, default=42)
    parser.add_argument("--det-vis-samples", type=int, default=20)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-vis-fallback-gt", action="store_true")
    parser.add_argument("--det-eval-only", action="store_true")
    parser.add_argument("--det-weights", type=str, default="")

    # Segmentation arguments
    parser.add_argument("--seg-data-root", type=Path, default=Path("data/CSDD_seg/CSDD_seg"))
    parser.add_argument("--seg-epochs", type=int, default=60)
    parser.add_argument("--seg-batch-size", type=int, default=4)
    parser.add_argument("--seg-lr", type=float, default=5e-4)
    parser.add_argument("--seg-image-size", type=int, default=640)
    parser.add_argument("--seg-num-classes", type=int, default=4)
    parser.add_argument("--seg-workers", type=int, default=0)
    parser.add_argument("--seg-seed", type=int, default=42)
    parser.add_argument("--seg-class-names", type=str, default="background,Scratch,Spot,Rust")
    parser.add_argument("--seg-max-train-samples", type=int, default=0)
    parser.add_argument("--seg-max-val-samples", type=int, default=0)
    parser.add_argument("--seg-max-test-samples", type=int, default=0)
    parser.add_argument("--seg-vis-fallback-gt", action="store_true")
    parser.add_argument("--seg-eval-only", action="store_true")
    parser.add_argument("--seg-weights", type=str, default="")
    parser.add_argument("--seg-vis-samples", type=int, default=20)
    parser.add_argument(
        "--with-result-figure",
        action="store_true",
        help="Generate extra composed comparison image after detection+segmentation.",
    )
    parser.add_argument("--result-image", type=Path, default=None, help="Output path of composed result image.")
    parser.add_argument("--result-det-class-names", type=str, default="Scratch,Spot,Rust")
    parser.add_argument("--result-seg-class-names", type=str, default="background,Scratch,Spot,Rust")
    parser.add_argument(
        "--result-pred-only",
        action="store_true",
        help="Use prediction only when generating final figure (disable GT fallback).",
    )
    parser.add_argument("--result-font-path", type=Path, default=None)
    return parser.parse_args()


def build_detection_command(args: argparse.Namespace, output_dir: Path) -> List[str]:
    cmd = [
        args.python,
        "scripts/train_detection.py",
        "--data-root",
        str(args.det_data_root),
        "--output-dir",
        str(output_dir),
        "--model",
        args.det_model,
        "--epochs",
        str(args.det_epochs),
        "--imgsz",
        str(args.det_imgsz),
        "--batch",
        str(args.det_batch),
        "--workers",
        str(args.det_workers),
        "--device",
        args.device,
        "--subset-size",
        str(args.det_subset_size),
        "--seed",
        str(args.det_seed),
        "--vis-samples",
        str(args.det_vis_samples),
        "--conf",
        str(args.det_conf),
    ]
    if args.det_class_names.strip():
        cmd.extend(["--class-names", args.det_class_names])
    if args.det_vis_fallback_gt:
        cmd.append("--vis-fallback-gt")
    if args.det_eval_only:
        cmd.append("--eval-only")
    if args.det_weights:
        cmd.extend(["--weights", args.det_weights])
    return cmd


def build_segmentation_command(args: argparse.Namespace, output_dir: Path) -> List[str]:
    cmd = [
        args.python,
        "scripts/train_segmentation.py",
        "--data-root",
        str(args.seg_data_root),
        "--output-dir",
        str(output_dir),
        "--epochs",
        str(args.seg_epochs),
        "--batch-size",
        str(args.seg_batch_size),
        "--lr",
        str(args.seg_lr),
        "--image-size",
        str(args.seg_image_size),
        "--num-classes",
        str(args.seg_num_classes),
        "--workers",
        str(args.seg_workers),
        "--device",
        args.device,
        "--seed",
        str(args.seg_seed),
        "--class-names",
        args.seg_class_names,
        "--max-train-samples",
        str(args.seg_max_train_samples),
        "--max-val-samples",
        str(args.seg_max_val_samples),
        "--max-test-samples",
        str(args.seg_max_test_samples),
        "--vis-samples",
        str(args.seg_vis_samples),
    ]
    if args.seg_vis_fallback_gt:
        cmd.append("--vis-fallback-gt")
    if args.seg_eval_only:
        cmd.append("--eval-only")
    if args.seg_weights:
        cmd.extend(["--weights", args.seg_weights])
    return cmd


def resolve_detection_weights(args: argparse.Namespace, detection_output_dir: Path) -> Path:
    return Path(args.det_weights) if args.det_weights else detection_output_dir / "train/weights/best.pt"


def resolve_segmentation_weights(args: argparse.Namespace, segmentation_output_dir: Path) -> Path:
    return Path(args.seg_weights) if args.seg_weights else segmentation_output_dir / "checkpoints/best.pt"


def build_result_figure_command(
    args: argparse.Namespace,
    detection_output_dir: Path,
    segmentation_output_dir: Path,
) -> List[str]:
    det_weights = resolve_detection_weights(args, detection_output_dir)
    seg_weights = resolve_segmentation_weights(args, segmentation_output_dir)
    result_image = args.result_image if args.result_image else args.output_root / "result.png"

    cmd = [
        args.python,
        "scripts/generate_result_figure.py",
        "--det-data-root",
        str(args.det_data_root),
        "--seg-data-root",
        str(args.seg_data_root),
        "--det-weights",
        str(det_weights),
        "--seg-weights",
        str(seg_weights),
        "--output",
        str(result_image),
        "--device",
        args.device,
        "--det-imgsz",
        str(args.det_imgsz),
        "--det-conf",
        str(args.det_conf),
        "--seg-image-size",
        str(args.seg_image_size),
        "--seg-num-classes",
        str(args.seg_num_classes),
        "--det-class-names",
        args.result_det_class_names,
        "--seg-class-names",
        args.result_seg_class_names,
        "--seed",
        str(args.det_seed),
        "--top-k",
        "2",
    ]
    if not args.result_pred_only:
        cmd.append("--fallback-to-gt")
    if args.result_font_path:
        cmd.extend(["--font-path", str(args.result_font_path)])
    return cmd


def run_command(command: List[str], task_name: str) -> None:
    print(f"\n[START] {task_name}", flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)
    print(f"[DONE] {task_name}", flush=True)


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    detection_output_dir = args.output_root / "detect"
    segmentation_output_dir = args.output_root / "segmentation"

    try:
        if args.task in {"all", "det"}:
            det_cmd = build_detection_command(args, detection_output_dir)
            run_command(det_cmd, "Defect Detection")

        if args.task in {"all", "seg"}:
            seg_cmd = build_segmentation_command(args, segmentation_output_dir)
            run_command(seg_cmd, "Defect Segmentation")

        if args.task == "all" and args.with_result_figure:
            figure_cmd = build_result_figure_command(args, detection_output_dir, segmentation_output_dir)
            run_command(figure_cmd, "Composed Result Figure")
    except subprocess.CalledProcessError as exc:
        print(f"\n[ERROR] Task failed with return code {exc.returncode}.")
        sys.exit(exc.returncode)

    print("\nAll selected tasks completed.")
    if args.task in {"all", "det"}:
        print(f"Detection metrics: {detection_output_dir / 'detection_metrics.json'}")
    if args.task in {"all", "seg"}:
        print(f"Segmentation metrics: {segmentation_output_dir / 'segmentation_metrics.json'}")
    if args.task == "all" and args.with_result_figure:
        final_path = args.result_image if args.result_image else args.output_root / "result.png"
        print(f"Result figure: {final_path}")


if __name__ == "__main__":
    main()
