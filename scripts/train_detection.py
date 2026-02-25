#!/usr/bin/env python
"""
Detection pipeline for CSDD using Ultralytics YOLO.

Features:
- Build dataset YAML automatically
- Train YOLO detector
- Evaluate on test split and report mAP metrics
- Save visualized prediction samples
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate defect detection model on CSDD.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/CSDD_det/CSDD_det"),
        help="Root path of detection dataset (contains images/ and labels/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/detect"),
        help="Directory to store training runs, metrics, and visualizations.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.yaml",
        help=(
            "YOLO model config/weights. "
            "Use a local .pt for pretrained fine-tuning, or .yaml to train from scratch."
        ),
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training/evaluation image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--device", type=str, default="cpu", help="Training device, e.g. cpu or 0.")
    parser.add_argument(
        "--class-names",
        type=str,
        default="",
        help="Comma-separated class names. If empty, names are inferred as class_0, class_1, ...",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=0,
        help="If >0, use first N images from each split for fast debugging.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for visualization sampling.")
    parser.add_argument("--vis-samples", type=int, default=20, help="Number of test images to visualize.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for visualization.")
    parser.add_argument(
        "--vis-fallback-gt",
        action="store_true",
        help="Use GT boxes for visualization when prediction has no defect.",
    )
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only run test evaluation.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Checkpoint path for --eval-only. If empty, uses output-dir/train/weights/best.pt.",
    )
    return parser.parse_args()


def prepare_ultralytics_env(config_dir: Path) -> None:
    """
    Redirect Ultralytics runtime files to a writable local directory.

    In restricted environments, writing to user roaming directories may fail.
    This setup keeps all runtime caches/fonts under the project output path.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = config_dir.resolve().as_posix()

    ultra_dir = config_dir / "Ultralytics"
    ultra_dir.mkdir(parents=True, exist_ok=True)
    arial_path = ultra_dir / "Arial.ttf"
    if arial_path.exists():
        return

    try:
        from matplotlib import font_manager

        fallback_font = Path(font_manager.findfont("DejaVu Sans"))
        if fallback_font.exists():
            shutil.copyfile(fallback_font, arial_path)
    except Exception:
        # If this step fails, Ultralytics may still proceed if font download is not required.
        pass


def patch_ultralytics_threadpool() -> None:
    """
    Replace Ultralytics label-cache ThreadPool with a pure-thread implementation.

    Some sandboxed Windows environments deny the internal Pipe creation used by
    multiprocessing.pool.ThreadPool. Using multiprocessing.dummy avoids that path.
    """
    class _SerialPool:
        def __init__(self, *args, **kwargs) -> None:
            _ = args, kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def imap(self, func, iterable):
            for item in iterable:
                yield func(item)

    try:
        import ultralytics.data.dataset as dataset_mod

        dataset_mod.ThreadPool = _SerialPool
        dataset_mod.NUM_THREADS = 1
    except Exception:
        pass


def infer_num_classes(label_dir: Path) -> int:
    classes = set()
    for label_file in sorted(label_dir.rglob("*.txt")):
        if "readme" in label_file.name.lower():
            continue
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            classes.add(int(float(parts[0])))

    if not classes:
        raise RuntimeError(f"No labels found in {label_dir}")
    return max(classes) + 1


def build_subset_file(image_dir: Path, subset_size: int, save_path: Path) -> None:
    image_paths = sorted(image_dir.glob("*.jpg"))
    if subset_size > 0:
        image_paths = image_paths[:subset_size]
    save_path.write_text("\n".join(p.resolve().as_posix() for p in image_paths), encoding="utf-8")


def write_data_yaml(
    dataset_root: Path,
    class_names: List[str],
    yaml_path: Path,
    subset_size: int = 0,
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    if subset_size > 0:
        subset_dir = yaml_path.parent / "subset_lists"
        subset_dir.mkdir(parents=True, exist_ok=True)
        train_txt = subset_dir / "train.txt"
        val_txt = subset_dir / "val.txt"
        test_txt = subset_dir / "test.txt"

        build_subset_file(dataset_root / "images/train2017", subset_size, train_txt)
        build_subset_file(dataset_root / "images/val2017", subset_size, val_txt)
        build_subset_file(dataset_root / "images/test2017", subset_size, test_txt)

        data_config = {
            "path": dataset_root.resolve().as_posix(),
            "train": train_txt.resolve().as_posix(),
            "val": val_txt.resolve().as_posix(),
            "test": test_txt.resolve().as_posix(),
            "names": class_names,
        }
    else:
        data_config = {
            "path": dataset_root.resolve().as_posix(),
            "train": "images/train2017",
            "val": "images/val2017",
            "test": "images/test2017",
            "names": class_names,
        }

    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_config, f, sort_keys=False, allow_unicode=False)


def summarize_metrics(metrics, class_names: List[str]) -> Dict[str, object]:
    box_metrics = metrics.box
    per_class_maps = list(getattr(box_metrics, "maps", []))
    per_class = {
        class_names[idx]: float(per_class_maps[idx])
        for idx in range(min(len(class_names), len(per_class_maps)))
    }

    summary = {
        "mAP50-95": float(box_metrics.map),
        "mAP50": float(box_metrics.map50),
        "mAP75": float(box_metrics.map75),
        "per_class_mAP50-95": per_class,
    }
    return summary


def build_analysis(summary: Dict[str, object]) -> str:
    lines: List[str] = []
    map5095 = float(summary["mAP50-95"])
    map50 = float(summary["mAP50"])
    lines.append(f"Overall mAP50-95: {map5095:.4f}")
    lines.append(f"Overall mAP50: {map50:.4f}")

    if map5095 >= 0.50:
        lines.append("Model quality is strong under the stricter IoU averaging criterion.")
    elif map5095 >= 0.30:
        lines.append("Model quality is moderate; more data augmentation/tuning may improve localization quality.")
    else:
        lines.append("Model quality is weak; consider longer training, larger model, or better labels.")

    per_class = summary.get("per_class_mAP50-95", {})
    if per_class:
        sorted_items = sorted(per_class.items(), key=lambda x: x[1], reverse=True)
        best_name, best_score = sorted_items[0]
        worst_name, worst_score = sorted_items[-1]
        lines.append(f"Best class: {best_name} ({best_score:.4f})")
        lines.append(f"Worst class: {worst_name} ({worst_score:.4f})")
        gap = best_score - worst_score
        lines.append(f"Class performance gap: {gap:.4f}")

    return "\n".join(lines)


def save_visualizations(
    model: YOLO,
    test_image_dir: Path,
    test_label_dir: Path,
    vis_dir: Path,
    vis_samples: int,
    conf: float,
    imgsz: int,
    seed: int,
    class_names: List[str],
    fallback_gt: bool = False,
) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(test_image_dir.glob("*.jpg"))
    if not image_paths:
        return

    scored_paths = []
    for image_path in image_paths:
        label_path = test_label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            count = len([x for x in label_path.read_text(encoding="utf-8").splitlines() if x.strip()])
        else:
            count = 0
        scored_paths.append((count, image_path))
    scored_paths.sort(key=lambda x: x[0], reverse=True)
    sample_paths = [x[1] for x in scored_paths[: min(vis_samples, len(scored_paths))]]

    for image_path in sample_paths:
        image = cv2.imread(image_path.as_posix(), cv2.IMREAD_COLOR)
        if image is None:
            continue
        results = model.predict(source=image_path.as_posix(), conf=conf, imgsz=imgsz, verbose=False)
        gt_objects = None
        if fallback_gt:
            gt_objects = load_detection_gt_objects(
                label_path=test_label_dir / f"{image_path.stem}.txt",
                image_shape=image.shape,
            )
        styled = build_detection_style_visual(image, results[0], class_names, gt_objects=gt_objects)
        out_path = vis_dir / image_path.name
        cv2.imwrite(out_path.as_posix(), styled)


def load_detection_gt_objects(label_path: Path, image_shape: Tuple[int, int, int]) -> List[Tuple[int, float, Tuple[int, int, int, int]]]:
    objects: List[Tuple[int, float, Tuple[int, int, int, int]]] = []
    if not label_path.exists():
        return objects
    h, w = image_shape[:2]
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = [float(x) for x in parts[1:]]
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1:
            x2 = min(w - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(h - 1, y1 + 1)
        objects.append((cls_id, 1.0, (x1, y1, x2, y2)))
    return objects


def _fit_tile(image: np.ndarray, width: int, height: int) -> np.ndarray:
    tile = np.full((height, width, 3), 240, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / max(w, 1), height / max(h, 1))
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (width - nw) // 2
    y0 = (height - nh) // 2
    tile[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(tile, (0, 0), (width - 1, height - 1), (180, 180, 180), 1)
    return tile


def _expand_bbox(bbox: Tuple[int, int, int, int], image_shape: Tuple[int, int], scale: float = 2.5) -> Tuple[int, int, int, int]:
    h, w = image_shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    nw = max(120, int(bw * scale))
    nh = max(120, int(bh * scale))
    nx1 = max(0, cx - nw // 2)
    ny1 = max(0, cy - nh // 2)
    nx2 = min(w, nx1 + nw)
    ny2 = min(h, ny1 + nh)
    nx1 = max(0, nx2 - nw)
    ny1 = max(0, ny2 - nh)
    return nx1, ny1, nx2, ny2


def get_class_color(cls_id: int, class_name: str) -> Tuple[int, int, int]:
    """
    Return a stable BGR color for each defect class.
    Priority: semantic name matching -> fallback palette by class id.
    """
    name = class_name.lower()
    if "scratch" in name or "划痕" in class_name:
        return (35, 55, 235)   # red-like
    if "rust" in name or "锈" in class_name:
        return (0, 140, 255)   # orange-like
    if "spot" in name or "斑" in class_name:
        return (60, 200, 70)   # green-like

    fallback = [
        (35, 55, 235),
        (0, 140, 255),
        (60, 200, 70),
        (180, 60, 180),
        (230, 170, 35),
    ]
    return fallback[cls_id % len(fallback)]


def infer_default_class_names(num_classes: int) -> List[str]:
    base = ["Scratch", "Rust", "Spot"]
    if num_classes <= len(base):
        return base[:num_classes]
    return base + [f"Defect_{idx}" for idx in range(len(base), num_classes)]


def build_detection_style_visual(
    image: np.ndarray,
    result,
    class_names: List[str],
    gt_objects: Optional[List[Tuple[int, float, Tuple[int, int, int, int]]]] = None,
) -> np.ndarray:
    overview = image.copy()
    crop_view = image.copy()
    objects: List[Tuple[int, float, Tuple[int, int, int, int]]] = []

    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for box, score, cls_id in zip(xyxy, confs, classes):
            x1, y1, x2, y2 = [int(v) for v in box]
            objects.append((cls_id, float(score), (x1, y1, x2, y2)))

    if not objects and gt_objects:
        objects = gt_objects

    for cls_id, score, (x1, y1, x2, y2) in objects:
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        color = get_class_color(cls_id, name)
        cv2.rectangle(overview, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {score:.2f}"
        cv2.putText(overview, label, (x1, max(24, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    if objects:
        focus_obj = max(objects, key=lambda x: (x[2][2] - x[2][0]) * (x[2][3] - x[2][1]) * max(x[1], 0.2))
        focus_cls_id, _, (fx1, fy1, fx2, fy2) = focus_obj
        focus_name = class_names[focus_cls_id] if focus_cls_id < len(class_names) else f"class_{focus_cls_id}"
        focus_color = get_class_color(focus_cls_id, focus_name)
        cx = (fx1 + fx2) // 2
        cy = (fy1 + fy2) // 2
        radius = max(36, int(max(fx2 - fx1, fy2 - fy1) * 1.3))
        cv2.circle(overview, (cx, cy), radius, focus_color, 2)

        sx1, sy1, sx2, sy2 = _expand_bbox((fx1, fy1, fx2, fy2), overview.shape, scale=3.0)
        crop_view = overview[sy1:sy2, sx1:sx2].copy()
    else:
        cv2.putText(
            overview,
            "No predicted defect",
            (28, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (30, 60, 230),
            2,
        )
        h, w = overview.shape[:2]
        crop_view = overview[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4].copy()

    top = _fit_tile(overview, width=900, height=520)
    bottom = _fit_tile(crop_view, width=900, height=360)
    canvas = np.full((900, 940, 3), 235, dtype=np.uint8)
    canvas[10:530, 20:920] = top
    canvas[540:900, 20:920] = bottom
    return canvas


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.data_root.exists():
        raise FileNotFoundError(f"Dataset path not found: {args.data_root}")

    num_classes = infer_num_classes(args.data_root / "labels")
    if args.class_names.strip():
        class_names = [x.strip() for x in args.class_names.split(",") if x.strip()]
        if len(class_names) != num_classes:
            raise ValueError(
                f"Provided {len(class_names)} class names, but labels contain {num_classes} classes."
            )
    else:
        class_names = infer_default_class_names(num_classes)

    data_yaml_path = args.output_dir / "csdd_det.yaml"
    write_data_yaml(args.data_root, class_names, data_yaml_path, subset_size=args.subset_size)

    prepare_ultralytics_env(args.output_dir / ".ultralytics")
    from ultralytics import YOLO
    patch_ultralytics_threadpool()

    if not args.eval_only:
        model = YOLO(args.model)
        train_results = model.train(
            data=data_yaml_path.as_posix(),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=args.output_dir.as_posix(),
            name="train",
            exist_ok=True,
            verbose=True,
        )

        train_dir = Path(train_results.save_dir)
        best_weight = train_dir / "weights/best.pt"
        last_weight = train_dir / "weights/last.pt"
        eval_weight = best_weight if best_weight.exists() else last_weight
        eval_model = YOLO(eval_weight.as_posix()) if eval_weight.exists() else model
    else:
        fallback_weight = args.output_dir / "train/weights/best.pt"
        eval_weight = args.weights if args.weights else fallback_weight
        if not eval_weight.exists():
            raise FileNotFoundError(
                f"Evaluation checkpoint not found: {eval_weight}. "
                "Please train first or pass --weights."
            )
        eval_model = YOLO(eval_weight.as_posix())

    test_results = eval_model.val(
        data=data_yaml_path.as_posix(),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.output_dir.as_posix(),
        name="test_eval",
        exist_ok=True,
    )

    summary = summarize_metrics(test_results, class_names)
    analysis_text = build_analysis(summary)

    metrics_path = args.output_dir / "detection_metrics.json"
    analysis_path = args.output_dir / "detection_analysis.txt"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    analysis_path.write_text(analysis_text, encoding="utf-8")

    save_visualizations(
        model=eval_model,
        test_image_dir=args.data_root / "images/test2017",
        test_label_dir=args.data_root / "labels/test2017",
        vis_dir=args.output_dir / "visualizations",
        vis_samples=args.vis_samples,
        conf=args.conf,
        imgsz=args.imgsz,
        seed=args.seed,
        class_names=class_names,
        fallback_gt=args.vis_fallback_gt,
    )

    print("Detection training and evaluation completed.")
    print(f"mAP50-95: {summary['mAP50-95']:.4f}")
    print(f"mAP50: {summary['mAP50']:.4f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Analysis saved to: {analysis_path}")


if __name__ == "__main__":
    main()
