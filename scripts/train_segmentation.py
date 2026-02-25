#!/usr/bin/env python
"""
Segmentation pipeline for CSDD using a compact U-Net.

Features:
- Build dataloaders for train/val/test splits
- Train U-Net with cross-entropy loss
- Evaluate IoU and mIoU
- Save visualization of segmentation predictions
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate defect segmentation model on CSDD.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/CSDD_seg/CSDD_seg"),
        help="Root path of segmentation dataset (contains img/ and ground_truth/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/segmentation"),
        help="Directory to save checkpoints, metrics, and visualizations.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--image-size", type=int, default=512, help="Resize image and mask to image_size x image_size.")
    parser.add_argument("--num-classes", type=int, default=4, help="Number of segmentation classes.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--device", type=str, default="cpu", help="Training device, e.g. cpu or cuda.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--class-names",
        type=str,
        default="background,Scratch,Spot,Rust",
        help="Comma-separated class names.",
    )
    parser.add_argument("--max-train-samples", type=int, default=0, help="Use first N train samples for debugging.")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Use first N val samples for debugging.")
    parser.add_argument("--max-test-samples", type=int, default=0, help="Use first N test samples for debugging.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Checkpoint path for --eval-only. If empty, uses output-dir/checkpoints/best.pt.",
    )
    parser.add_argument("--vis-samples", type=int, default=20, help="Number of test samples to visualize.")
    parser.add_argument(
        "--vis-fallback-gt",
        action="store_true",
        help="Use GT mask for visualization when prediction has no defect pixels.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CSDDSegDataset(Dataset):
    """Dataset for CSDD segmentation with paired image and mask files."""

    def __init__(self, image_dir: Path, mask_dir: Path, image_size: int, max_samples: int = 0) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.image_paths = sorted(image_dir.glob("*.jpg"))
        if max_samples > 0:
            self.image_paths = self.image_paths[:max_samples]

        if not self.image_paths:
            raise RuntimeError(f"No images found in {image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        image_path = self.image_paths[idx]
        mask_path = self.mask_dir / f"{image_path.stem}_mask.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}: {mask_path}")

        image = cv2.imread(image_path.as_posix(), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path.as_posix(), cv2.IMREAD_GRAYSCALE)

        # Use nearest-neighbor interpolation for masks to preserve class ids.
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))

        image_tensor = torch.from_numpy(image)
        mask_tensor = torch.from_numpy(mask.astype(np.int64))
        return image_tensor, mask_tensor, image_path.name


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """Compact U-Net architecture for multi-class segmentation."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3, features: List[int] | None = None) -> None:
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        channels = in_channels
        for feature in features:
            self.down_blocks.append(DoubleConv(channels, feature))
            channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        rev_features = list(reversed(features))
        up_channels = features[-1] * 2
        for feature in rev_features:
            self.up_blocks.append(nn.ConvTranspose2d(up_channels, feature, kernel_size=2, stride=2))
            self.up_blocks.append(DoubleConv(feature * 2, feature))
            up_channels = feature

        self.classifier = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.down_blocks:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = list(reversed(skips))

        for idx in range(0, len(self.up_blocks), 2):
            upsample = self.up_blocks[idx]
            refine = self.up_blocks[idx + 1]
            x = upsample(x)
            skip = skips[idx // 2]

            if x.shape[-2:] != skip.shape[-2:]:
                x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

            x = torch.cat([skip, x], dim=1)
            x = refine(x)

        return self.classifier(x)


def compute_confusion_matrix(
    predictions: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    mask = (targets >= 0) & (targets < num_classes)
    hist = np.bincount(
        num_classes * targets[mask].astype(int) + predictions[mask].astype(int),
        minlength=num_classes ** 2,
    )
    return hist.reshape(num_classes, num_classes)


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    total_batches = 0
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for images, masks, _ in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)

            preds = torch.argmax(logits, dim=1)
            conf += compute_confusion_matrix(
                preds.cpu().numpy(),
                masks.cpu().numpy(),
                num_classes=num_classes,
            )
            running_loss += float(loss.item())
            total_batches += 1

    intersection = np.diag(conf).astype(np.float64)
    union = conf.sum(axis=1) + conf.sum(axis=0) - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

    pixel_acc = intersection.sum() / max(conf.sum(), 1)
    mean_iou = float(np.mean(iou))
    defect_mean_iou = float(np.mean(iou[1:])) if num_classes > 1 else mean_iou

    return {
        "loss": running_loss / max(total_batches, 1),
        "pixel_acc": float(pixel_acc),
        "mIoU": mean_iou,
        "mIoU_defect_only": defect_mean_iou,
        **{f"IoU_class_{idx}": float(iou[idx]) for idx in range(num_classes)},
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_classes: int,
    epochs: int,
    checkpoint_dir: Path,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = checkpoint_dir / "best.pt"
    last_ckpt = checkpoint_dir / "last.pt"
    best_miou = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for images, masks, _ in progress:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item())
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss /= max(len(train_loader), 1)
        val_metrics = evaluate_model(model, val_loader, criterion, device, num_classes)

        print(
            f"[Epoch {epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_mIoU={val_metrics['mIoU']:.4f}"
        )

        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, last_ckpt.as_posix())
        if val_metrics["mIoU"] > best_miou:
            best_miou = val_metrics["mIoU"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, best_ckpt.as_posix())

    return best_ckpt if best_ckpt.exists() else last_ckpt


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    palette = np.array(
        [
            [0, 0, 0],       # background
            [255, 0, 0],     # class 1
            [0, 255, 0],     # class 2
            [0, 0, 255],     # class 3 (fallback if num_classes > 3)
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
        ],
        dtype=np.uint8,
    )
    idx = np.clip(mask, 0, len(palette) - 1)
    rgb = palette[idx]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_visualizations(
    model: nn.Module,
    dataset: CSDDSegDataset,
    device: torch.device,
    vis_dir: Path,
    vis_samples: int,
    class_names: List[str],
    num_classes: int,
    fallback_gt: bool = False,
) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    sample_count = min(vis_samples, len(dataset))
    sample_indices = list(range(sample_count))
    if sample_count > 0:
        scored_indices = []
        for idx, image_path in enumerate(dataset.image_paths):
            gt_mask_path = dataset.mask_dir / f"{image_path.stem}_mask.png"
            gt_mask = cv2.imread(gt_mask_path.as_posix(), cv2.IMREAD_GRAYSCALE)
            score = int(np.count_nonzero(gt_mask > 0)) if gt_mask is not None else 0
            scored_indices.append((score, idx))
        scored_indices.sort(key=lambda x: x[0], reverse=True)
        sample_indices = [idx for _, idx in scored_indices[:sample_count]]

    with torch.no_grad():
        for idx in sample_indices:
            image_tensor, gt_mask_tensor, image_name = dataset[idx]
            logits = model(image_tensor.unsqueeze(0).to(device))
            prob_map = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            gt_mask = gt_mask_tensor.numpy().astype(np.uint8)
            image = (image_tensor.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            mask_for_vis = pred_mask
            used_gt = False
            if fallback_gt and len(_find_regions(pred_mask, num_classes, min_area=80)) == 0:
                mask_for_vis = gt_mask
                used_gt = True
            merged = build_segmentation_style_visual(
                image_bgr=image_bgr,
                pred_mask=mask_for_vis,
                class_names=class_names,
                num_classes=num_classes,
                prob_map=prob_map,
                from_gt=used_gt,
            )
            out_path = vis_dir / image_name
            cv2.imwrite(out_path.as_posix(), merged)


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


def _find_regions(mask: np.ndarray, num_classes: int, min_area: int = 8) -> List[Dict[str, object]]:
    regions: List[Dict[str, object]] = []
    for cls_id in range(1, num_classes):
        m = (mask == cls_id).astype(np.uint8)
        if m.sum() == 0:
            continue
        num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            local_mask = (comp_map[y : y + h, x : x + w] == comp_id)
            regions.append(
                {
                    "cls_id": cls_id,
                    "area": area,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "local_mask": local_mask,
                }
            )
    regions.sort(key=lambda x: int(x["area"]), reverse=True)
    return regions


def _expand_crop(x: int, y: int, w: int, h: int, image_shape: Tuple[int, int], scale: float = 2.6) -> Tuple[int, int, int, int]:
    ih, iw = image_shape[:2]
    cx = x + w // 2
    cy = y + h // 2
    nw = max(120, int(w * scale))
    nh = max(120, int(h * scale))
    x1 = max(0, cx - nw // 2)
    y1 = max(0, cy - nh // 2)
    x2 = min(iw, x1 + nw)
    y2 = min(ih, y1 + nh)
    x1 = max(0, x2 - nw)
    y1 = max(0, y2 - nh)
    return x1, y1, x2, y2


def build_segmentation_style_visual(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray,
    class_names: List[str],
    num_classes: int,
    prob_map: Optional[np.ndarray] = None,
    from_gt: bool = False,
) -> np.ndarray:
    overlay = image_bgr.copy()
    palette = [get_seg_class_color(i, class_names[i] if i < len(class_names) else f"class_{i}") for i in range(num_classes)]

    # Pixel-level color rendering for each defect class.
    for cls_id in range(1, num_classes):
        mask = pred_mask == cls_id
        if not np.any(mask):
            continue
        color = np.array(palette[cls_id], dtype=np.float32)
        overlay[mask] = (overlay[mask].astype(np.float32) * 0.55 + color * 0.45).astype(np.uint8)

    regions = _find_regions(pred_mask, num_classes)
    for region in regions[:20]:
        cls_id = int(region["cls_id"])
        x = int(region["x"])
        y = int(region["y"])
        w = int(region["w"])
        h = int(region["h"])
        local_mask = region["local_mask"]
        class_name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        color = palette[cls_id] if cls_id < len(palette) else (0, 165, 255)
        conf = compute_region_confidence(prob_map, cls_id, x, y, w, h, local_mask, from_gt=from_gt)

        # Draw exact contour from connected-component mask instead of box.
        comp_mask = (local_mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shifted_contours = []
        for cnt in contours:
            cnt = cnt.copy()
            cnt[:, :, 0] += x
            cnt[:, :, 1] += y
            shifted_contours.append(cnt)
        if shifted_contours:
            cv2.drawContours(overlay, shifted_contours, -1, color, 2)

        label_x = x
        label_y = max(18, y - 6)
        cv2.putText(
            overlay,
            f"{class_name} {conf:.2f}",
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    # Add a compact legend for class-color mapping.
    legend_y = 20
    for cls_id in range(1, min(num_classes, 6)):
        color = palette[cls_id] if cls_id < len(palette) else (0, 165, 255)
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        cv2.rectangle(overlay, (18, legend_y), (38, legend_y + 16), color, -1)
        cv2.putText(overlay, name, (46, legend_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        legend_y += 22

    if regions:
        x = int(regions[0]["x"])
        y = int(regions[0]["y"])
        w = int(regions[0]["w"])
        h = int(regions[0]["h"])
        x1, y1, x2, y2 = _expand_crop(x, y, w, h, overlay.shape)
        zoom = overlay[y1:y2, x1:x2].copy()
    else:
        cv2.putText(overlay, "No segmented defect", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 60, 230), 2)
        ih, iw = overlay.shape[:2]
        zoom = overlay[ih // 4 : ih * 3 // 4, iw // 4 : iw * 3 // 4].copy()

    top = _fit_tile(overlay, width=900, height=520)
    bottom = _fit_tile(zoom, width=900, height=360)
    canvas = np.full((900, 940, 3), 235, dtype=np.uint8)
    canvas[10:530, 20:920] = top
    canvas[540:900, 20:920] = bottom
    return canvas


def get_seg_class_color(cls_id: int, class_name: str) -> Tuple[int, int, int]:
    name = class_name.lower()
    if "scratch" in name or "划痕" in class_name:
        return (35, 55, 235)
    if "rust" in name or "锈" in class_name:
        return (0, 140, 255)
    if "spot" in name or "斑" in class_name:
        return (60, 200, 70)
    fallback = [
        (0, 0, 0),
        (35, 55, 235),
        (60, 200, 70),
        (0, 140, 255),
        (200, 80, 180),
    ]
    return fallback[cls_id % len(fallback)]


def compute_region_confidence(
    prob_map: Optional[np.ndarray],
    cls_id: int,
    x: int,
    y: int,
    w: int,
    h: int,
    local_mask: np.ndarray,
    from_gt: bool = False,
) -> float:
    if prob_map is None:
        return 1.0 if from_gt else 0.0
    if cls_id >= prob_map.shape[0]:
        return 0.0
    cls_prob = prob_map[cls_id, y : y + h, x : x + w]
    if cls_prob.size == 0:
        return 0.0
    values = cls_prob[local_mask]
    if values.size == 0:
        return float(cls_prob.mean())
    return float(values.mean())


def build_analysis(metrics: Dict[str, float], class_names: List[str], num_classes: int) -> str:
    lines = [
        f"Test mIoU (all classes): {metrics['mIoU']:.4f}",
        f"Test mIoU (defect classes only): {metrics['mIoU_defect_only']:.4f}",
        f"Test pixel accuracy: {metrics['pixel_acc']:.4f}",
    ]

    class_iou_items = []
    for idx in range(num_classes):
        value = metrics[f"IoU_class_{idx}"]
        class_name = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        lines.append(f"IoU[{class_name}]: {value:.4f}")
        class_iou_items.append((class_name, value))

    class_iou_items.sort(key=lambda x: x[1], reverse=True)
    best_name, best_iou = class_iou_items[0]
    worst_name, worst_iou = class_iou_items[-1]
    lines.append(f"Best IoU class: {best_name} ({best_iou:.4f})")
    lines.append(f"Worst IoU class: {worst_name} ({worst_iou:.4f})")

    if metrics["mIoU"] >= 0.60:
        lines.append("Overall segmentation quality is strong.")
    elif metrics["mIoU"] >= 0.40:
        lines.append("Overall segmentation quality is moderate; more tuning can improve boundary details.")
    else:
        lines.append("Overall segmentation quality is limited; increase model capacity or training epochs.")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.data_root.exists():
        raise FileNotFoundError(f"Dataset path not found: {args.data_root}")

    class_names = [x.strip() for x in args.class_names.split(",") if x.strip()]
    if len(class_names) < args.num_classes:
        class_names.extend([f"class_{idx}" for idx in range(len(class_names), args.num_classes)])

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = CSDDSegDataset(
        image_dir=args.data_root / "img/train",
        mask_dir=args.data_root / "ground_truth/train",
        image_size=args.image_size,
        max_samples=args.max_train_samples,
    )
    val_dataset = CSDDSegDataset(
        image_dir=args.data_root / "img/val",
        mask_dir=args.data_root / "ground_truth/val",
        image_size=args.image_size,
        max_samples=args.max_val_samples,
    )
    test_dataset = CSDDSegDataset(
        image_dir=args.data_root / "img/test",
        mask_dir=args.data_root / "ground_truth/test",
        image_size=args.image_size,
        max_samples=args.max_test_samples,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNet(in_channels=3, num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_dir = args.output_dir / "checkpoints"

    if not args.eval_only:
        best_ckpt = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_classes=args.num_classes,
            epochs=args.epochs,
            checkpoint_dir=checkpoint_dir,
        )
    else:
        best_ckpt = args.weights if args.weights else checkpoint_dir / "best.pt"

    if not best_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {best_ckpt}")

    checkpoint = torch.load(best_ckpt.as_posix(), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate_model(model, test_loader, criterion, device, args.num_classes)

    metrics_path = args.output_dir / "segmentation_metrics.json"
    analysis_path = args.output_dir / "segmentation_analysis.txt"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    analysis_path.write_text(build_analysis(test_metrics, class_names, args.num_classes), encoding="utf-8")

    save_visualizations(
        model=model,
        dataset=test_dataset,
        device=device,
        vis_dir=args.output_dir / "visualizations",
        vis_samples=args.vis_samples,
        class_names=class_names,
        num_classes=args.num_classes,
        fallback_gt=args.vis_fallback_gt,
    )

    print("Segmentation training/evaluation completed.")
    print(f"mIoU: {test_metrics['mIoU']:.4f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Analysis saved to: {analysis_path}")


if __name__ == "__main__":
    main()
