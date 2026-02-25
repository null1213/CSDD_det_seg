#!/usr/bin/env python
"""
Generate a final visualization image similar to the target result.png style.

Output layout:
- Left panel: defect detection (2 full images + 2 zoomed crops)
- Right panel: defect segmentation (2 full images + 2 zoomed crops)
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from train_segmentation import UNet


@dataclass
class DetObj:
    cls_id: int
    score: float
    xyxy: Tuple[int, int, int, int]


@dataclass
class SegRegion:
    cls_id: int
    area: float
    bbox: Tuple[int, int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final result figure for detection + segmentation.")
    parser.add_argument("--det-data-root", type=Path, default=Path("data/CSDD_det/CSDD_det"))
    parser.add_argument("--seg-data-root", type=Path, default=Path("data/CSDD_seg/CSDD_seg"))
    parser.add_argument("--det-weights", type=Path, default=Path("outputs/detect/train/weights/best.pt"))
    parser.add_argument("--seg-weights", type=Path, default=Path("outputs/segmentation/checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/result.png"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--det-imgsz", type=int, default=640)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--seg-image-size", type=int, default=512)
    parser.add_argument("--seg-num-classes", type=int, default=4)
    parser.add_argument("--det-class-names", type=str, default="Scratch,Spot,Rust")
    parser.add_argument("--seg-class-names", type=str, default="background,Scratch,Spot,Rust")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=2, help="Number of images for each task panel (recommended: 2).")
    parser.add_argument("--fallback-to-gt", action="store_true", help="Fallback to GT if prediction has no defects.")
    parser.add_argument("--font-path", type=Path, default=None, help="Optional custom font for Chinese captions.")
    return parser.parse_args()


def prepare_ultralytics_env(config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = config_dir.resolve().as_posix()
    ultra_dir = config_dir / "Ultralytics"
    ultra_dir.mkdir(parents=True, exist_ok=True)


def split_class_names(raw: str, min_len: int, prefix: str) -> List[str]:
    names = [x.strip() for x in raw.split(",") if x.strip()]
    while len(names) < min_len:
        names.append(f"{prefix}_{len(names)}")
    return names


def choose_detection_images(det_data_root: Path, top_k: int) -> List[Path]:
    label_dir = det_data_root / "labels/test2017"
    image_dir = det_data_root / "images/test2017"
    candidates: List[Tuple[int, Path]] = []
    for txt in sorted(label_dir.glob("*.txt")):
        lines = [line.strip() for line in txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        image_path = image_dir / f"{txt.stem}.jpg"
        if image_path.exists():
            candidates.append((len(lines), image_path))
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = [x[1] for x in candidates[:top_k]]
    if len(selected) < top_k:
        for img in sorted(image_dir.glob("*.jpg")):
            if img not in selected:
                selected.append(img)
            if len(selected) >= top_k:
                break
    return selected


def choose_segmentation_images(seg_data_root: Path, top_k: int) -> List[Path]:
    image_dir = seg_data_root / "img/test"
    mask_dir = seg_data_root / "ground_truth/test"
    candidates: List[Tuple[int, Path]] = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        mask_path = mask_dir / f"{image_path.stem}_mask.png"
        if not mask_path.exists():
            continue
        mask = cv2.imread(mask_path.as_posix(), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        defect_pixels = int(np.count_nonzero(mask > 0))
        candidates.append((defect_pixels, image_path))
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = [x[1] for x in candidates[:top_k]]
    if len(selected) < top_k:
        for img in sorted(image_dir.glob("*.jpg")):
            if img not in selected:
                selected.append(img)
            if len(selected) >= top_k:
                break
    return selected


def to_xyxy_from_yolo(xc: float, yc: float, w: float, h: float, width: int, height: int) -> Tuple[int, int, int, int]:
    x1 = int((xc - w / 2.0) * width)
    y1 = int((yc - h / 2.0) * height)
    x2 = int((xc + w / 2.0) * width)
    y2 = int((yc + h / 2.0) * height)
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return x1, y1, x2, y2


def load_detection_gt(label_path: Path, width: int, height: int) -> List[DetObj]:
    objects: List[DetObj] = []
    if not label_path.exists():
        return objects
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, w, h = [float(x) for x in parts[1:]]
        xyxy = to_xyxy_from_yolo(xc, yc, w, h, width, height)
        objects.append(DetObj(cls_id=cls_id, score=1.0, xyxy=xyxy))
    return objects


def draw_det_objects(image: np.ndarray, objs: Sequence[DetObj], class_names: List[str]) -> np.ndarray:
    out = image.copy()
    for obj in objs:
        x1, y1, x2, y2 = obj.xyxy
        color = (42, 62, 213)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cls_name = class_names[obj.cls_id] if obj.cls_id < len(class_names) else f"class_{obj.cls_id}"
        label = f"{cls_name} {obj.score:.2f}"
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        tx2 = x1 + text_size[0] + 6
        ty1 = max(0, y1 - text_size[1] - 8)
        ty2 = max(0, y1)
        cv2.rectangle(out, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(out, label, (x1 + 3, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def safe_crop(image: np.ndarray, bbox: Tuple[int, int, int, int], scale: float = 2.2) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    crop_w = int(bw * scale)
    crop_h = int(bh * scale)
    crop_w = max(crop_w, min(w, 160))
    crop_h = max(crop_h, min(h, 160))
    nx1 = max(0, cx - crop_w // 2)
    ny1 = max(0, cy - crop_h // 2)
    nx2 = min(w, nx1 + crop_w)
    ny2 = min(h, ny1 + crop_h)
    nx1 = max(0, nx2 - crop_w)
    ny1 = max(0, ny2 - crop_h)
    return image[ny1:ny2, nx1:nx2].copy()


def fit_tile(image: np.ndarray, tile_size: int) -> np.ndarray:
    tile = np.full((tile_size, tile_size, 3), 235, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(tile_size / max(w, 1), tile_size / max(h, 1))
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (tile_size - nw) // 2
    y0 = (tile_size - nh) // 2
    tile[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(tile, (0, 0), (tile_size - 1, tile_size - 1), (180, 180, 180), 1)
    return tile


def extract_regions(mask: np.ndarray, num_classes: int) -> List[SegRegion]:
    regions: List[SegRegion] = []
    for cls_id in range(1, num_classes):
        cls_mask = (mask == cls_id).astype(np.uint8)
        if cls_mask.sum() == 0:
            continue
        contours, _ = cv2.findContours(cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 8:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            regions.append(SegRegion(cls_id=cls_id, area=area, bbox=(x, y, x + w, y + h)))
    regions.sort(key=lambda r: r.area, reverse=True)
    return regions


def overlay_segmentation(
    image: np.ndarray,
    mask: np.ndarray,
    class_names: List[str],
    num_classes: int,
    alpha: float = 0.45,
) -> np.ndarray:
    if mask.ndim == 3:
        mask = np.squeeze(mask)
        if mask.ndim == 3:
            mask = mask[:, :, 0]

    colors = [
        (0, 0, 0),
        (40, 40, 230),
        (40, 190, 40),
        (0, 165, 255),
        (180, 60, 180),
    ]
    out = image.copy()
    for cls_id in range(1, num_classes):
        if cls_id >= len(colors):
            color = (50 + cls_id * 20, 120, 200)
        else:
            color = colors[cls_id]
        region_mask = mask == cls_id
        if not np.any(region_mask):
            continue
        out[region_mask] = ((1.0 - alpha) * out[region_mask] + alpha * np.array(color)).astype(np.uint8)

    regions = extract_regions(mask, num_classes)
    for region in regions[:8]:
        x1, y1, x2, y2 = region.bbox
        color = colors[region.cls_id] if region.cls_id < len(colors) else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = class_names[region.cls_id] if region.cls_id < len(class_names) else f"class_{region.cls_id}"
        cv2.putText(out, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if regions:
        x1, y1, x2, y2 = regions[0].bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        radius = int(max(x2 - x1, y2 - y1) * 0.8)
        cv2.circle(out, (cx, cy), max(20, radius), (42, 62, 213), 2)
    return out


def load_font(font_path: Optional[Path], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: List[Path] = []
    if font_path:
        candidates.append(font_path)
    candidates.extend(
        [
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("C:/Windows/Fonts/simsun.ttc"),
        ]
    )
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(path.as_posix(), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_detection_tiles(args: argparse.Namespace, class_names: List[str]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    prepare_ultralytics_env(args.output.parent / ".ultralytics")
    from ultralytics import YOLO

    model = YOLO(args.det_weights.as_posix())
    selected_images = choose_detection_images(args.det_data_root, args.top_k)
    top_tiles: List[np.ndarray] = []
    bottom_tiles: List[np.ndarray] = []

    for image_path in selected_images:
        image = cv2.imread(image_path.as_posix(), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]

        result = model.predict(
            source=image_path.as_posix(),
            conf=args.det_conf,
            imgsz=args.det_imgsz,
            verbose=False,
            device=args.device,
        )[0]

        objs: List[DetObj] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy().astype(int)
            for box, score, cls_id in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = [int(v) for v in box]
                objs.append(DetObj(cls_id=cls_id, score=float(score), xyxy=(x1, y1, x2, y2)))

        if not objs and args.fallback_to_gt:
            gt_path = args.det_data_root / "labels/test2017" / f"{image_path.stem}.txt"
            objs = load_detection_gt(gt_path, w, h)

        full_vis = draw_det_objects(image, objs, class_names)
        top_tiles.append(full_vis)

        if objs:
            main_obj = max(objs, key=lambda o: (o.xyxy[2] - o.xyxy[0]) * (o.xyxy[3] - o.xyxy[1]))
            crop = safe_crop(full_vis, main_obj.xyxy, scale=2.6)
        else:
            cx1, cy1 = int(w * 0.25), int(h * 0.25)
            cx2, cy2 = int(w * 0.75), int(h * 0.75)
            crop = image[cy1:cy2, cx1:cx2].copy()
        bottom_tiles.append(crop)

    return top_tiles, bottom_tiles


def predict_seg_mask(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    image_size: int,
    num_classes: int,
    device: torch.device,
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = torch.from_numpy(tensor).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    pred = np.clip(pred, 0, max(num_classes - 1, 0))
    return cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)


def render_segmentation_tiles(
    args: argparse.Namespace,
    class_names: List[str],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, num_classes=args.seg_num_classes).to(device)
    checkpoint = torch.load(args.seg_weights.as_posix(), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    selected_images = choose_segmentation_images(args.seg_data_root, args.top_k)
    top_tiles: List[np.ndarray] = []
    bottom_tiles: List[np.ndarray] = []

    for image_path in selected_images:
        image = cv2.imread(image_path.as_posix(), cv2.IMREAD_COLOR)
        if image is None:
            continue

        pred_mask = predict_seg_mask(model, image, args.seg_image_size, args.seg_num_classes, device)
        mask_to_draw = pred_mask.copy()

        if args.fallback_to_gt and not np.any(mask_to_draw > 0):
            gt_path = args.seg_data_root / "ground_truth/test" / f"{image_path.stem}_mask.png"
            gt_mask = cv2.imread(gt_path.as_posix(), cv2.IMREAD_GRAYSCALE)
            if gt_mask is not None:
                mask_to_draw = gt_mask

        full_vis = overlay_segmentation(image, mask_to_draw, class_names, args.seg_num_classes)
        top_tiles.append(full_vis)

        regions = extract_regions(mask_to_draw, args.seg_num_classes)
        if regions:
            crop = safe_crop(full_vis, regions[0].bbox, scale=2.8)
        else:
            h, w = image.shape[:2]
            crop = image[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)].copy()
        bottom_tiles.append(crop)

    return top_tiles, bottom_tiles


def compose_result_figure(
    det_top: List[np.ndarray],
    det_bottom: List[np.ndarray],
    seg_top: List[np.ndarray],
    seg_bottom: List[np.ndarray],
    output_path: Path,
    font_path: Optional[Path],
) -> None:
    tile = 360
    gap = 10
    panel_w = tile * 2 + gap * 3
    panel_h = tile * 2 + gap * 3
    margin = 26
    center_gap = 86
    caption_h = 82

    canvas_w = margin * 2 + panel_w * 2 + center_gap
    canvas_h = margin + panel_h + caption_h + margin
    canvas = np.full((canvas_h, canvas_w, 3), 235, dtype=np.uint8)

    def place_panel(images_top: List[np.ndarray], images_bottom: List[np.ndarray], x0: int, y0: int) -> None:
        tiles = []
        for idx in range(2):
            if idx < len(images_top):
                tiles.append(fit_tile(images_top[idx], tile))
            else:
                tiles.append(np.full((tile, tile, 3), 240, dtype=np.uint8))
        for idx in range(2):
            if idx < len(images_bottom):
                tiles.append(fit_tile(images_bottom[idx], tile))
            else:
                tiles.append(np.full((tile, tile, 3), 240, dtype=np.uint8))

        positions = [
            (x0 + gap, y0 + gap),
            (x0 + gap * 2 + tile, y0 + gap),
            (x0 + gap, y0 + gap * 2 + tile),
            (x0 + gap * 2 + tile, y0 + gap * 2 + tile),
        ]
        for img, (px, py) in zip(tiles, positions):
            canvas[py : py + tile, px : px + tile] = img

        cv2.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + panel_h), (160, 160, 160), 2)

    left_x = margin
    right_x = margin + panel_w + center_gap
    top_y = margin
    place_panel(det_top, det_bottom, left_x, top_y)
    place_panel(seg_top, seg_bottom, right_x, top_y)

    cv2.line(
        canvas,
        (margin + panel_w + center_gap // 2, margin),
        (margin + panel_w + center_gap // 2, margin + panel_h),
        (180, 180, 180),
        2,
    )

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = load_font(font_path, size=48)

    left_text = "缺陷目标检测"
    right_text = "缺陷目标分割"
    lx = left_x + panel_w // 2
    rx = right_x + panel_w // 2
    ty = margin + panel_h + 20

    lt_bbox = draw.textbbox((0, 0), left_text, font=font)
    rt_bbox = draw.textbbox((0, 0), right_text, font=font)
    draw.text((lx - (lt_bbox[2] - lt_bbox[0]) // 2, ty), left_text, font=font, fill=(30, 30, 30))
    draw.text((rx - (rt_bbox[2] - rt_bbox[0]) // 2, ty), right_text, font=font, fill=(30, 30, 30))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(output_path.as_posix())


def validate_inputs(args: argparse.Namespace) -> None:
    if not args.det_data_root.exists():
        raise FileNotFoundError(f"Detection dataset path not found: {args.det_data_root}")
    if not args.seg_data_root.exists():
        raise FileNotFoundError(f"Segmentation dataset path not found: {args.seg_data_root}")
    if not args.det_weights.exists():
        raise FileNotFoundError(f"Detection weight not found: {args.det_weights}")
    if not args.seg_weights.exists():
        raise FileNotFoundError(f"Segmentation weight not found: {args.seg_weights}")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    validate_inputs(args)

    det_class_names = split_class_names(args.det_class_names, min_len=3, prefix="det")
    seg_class_names = split_class_names(args.seg_class_names, min_len=args.seg_num_classes, prefix="seg")

    det_top, det_bottom = render_detection_tiles(args, det_class_names)
    seg_top, seg_bottom = render_segmentation_tiles(args, seg_class_names)

    compose_result_figure(
        det_top=det_top,
        det_bottom=det_bottom,
        seg_top=seg_top,
        seg_bottom=seg_bottom,
        output_path=args.output,
        font_path=args.font_path,
    )

    print(f"Result figure saved to: {args.output}")


if __name__ == "__main__":
    main()
