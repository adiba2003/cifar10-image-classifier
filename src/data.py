"""CIFAR-10 dataset loading, data quality audit, strict splitting, and transforms."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import (
    CIFAR10_CLASSES,
    EDA_REPORT_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RAW_DATA_DIR,
    SAMPLES_DIR,
    SEED,
    VAL_SIZE,
    ensure_dirs,
)


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducible splits and training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_raw_cifar10(download: bool = True) -> tuple[datasets.CIFAR10, datasets.CIFAR10]:
    """Load official CIFAR-10 train (50k) and test (10k) datasets without transforms."""
    ensure_dirs()
    train_ds = datasets.CIFAR10(root=str(RAW_DATA_DIR), train=True, download=download, transform=None)
    test_ds = datasets.CIFAR10(root=str(RAW_DATA_DIR), train=False, download=download, transform=None)
    return train_ds, test_ds


def _md5_bytes(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()


def run_data_audit(
    train_ds: datasets.CIFAR10,
    test_ds: datasets.CIFAR10,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    save_path: Path = EDA_REPORT_PATH,
) -> dict[str, Any]:
    """Run comprehensive data quality, integrity, leakage, and EDA checks."""
    train_images = np.asarray(train_ds.data)  # (50000, 32, 32, 3), uint8
    train_labels = np.asarray(train_ds.targets)
    test_images = np.asarray(test_ds.data)    # (10000, 32, 32, 3), uint8
    test_labels = np.asarray(test_ds.targets)

    # 1. Schema, missing/NaN, and constant/blank image checks
    train_bad_shape = int(train_images.ndim != 4 or train_images.shape[1:] != (32, 32, 3))
    test_bad_shape = int(test_images.ndim != 4 or test_images.shape[1:] != (32, 32, 3))
    train_nan_inf = int(not np.isfinite(train_images.astype(np.float32)).all())
    test_nan_inf = int(not np.isfinite(test_images.astype(np.float32)).all())
    train_missing_labels = int(np.isnan(train_labels.astype(np.float32)).sum() + ((train_labels < 0) | (train_labels >= len(CIFAR10_CLASSES))).sum())
    test_missing_labels = int(np.isnan(test_labels.astype(np.float32)).sum() + ((test_labels < 0) | (test_labels >= len(CIFAR10_CLASSES))).sum())

    train_stds = train_images.reshape(len(train_images), -1).std(axis=1)
    test_stds = test_images.reshape(len(test_images), -1).std(axis=1)
    train_constant = int((train_stds < 1e-5).sum())
    test_constant = int((test_stds < 1e-5).sum())

    # 2. Exact duplicate & train-test overlap check (MD5 of raw pixels)
    train_hashes = [_md5_bytes(img) for img in train_images]
    test_hashes = [_md5_bytes(img) for img in test_images]

    train_hash_set = set(train_hashes)
    test_hash_set = set(test_hashes)
    train_internal_dups = len(train_hashes) - len(train_hash_set)
    test_internal_dups = len(test_hashes) - len(test_hash_set)
    train_test_overlap = len(train_hash_set.intersection(test_hash_set))

    # Split-level overlap check between our stratified train & val
    split_train_hashes = {train_hashes[i] for i in train_indices}
    split_val_hashes = {train_hashes[i] for i in val_indices}
    train_val_overlap = len(split_train_hashes.intersection(split_val_hashes))

    # 3. Pixel stats strictly on TRAIN SPLIT (no val/test leakage)
    split_train_imgs = train_images[train_indices].astype(np.float32) / 255.0
    channel_mean = split_train_imgs.mean(axis=(0, 1, 2)).tolist()
    channel_std = split_train_imgs.std(axis=(0, 1, 2)).tolist()

    # 4. Brightness and contrast distributions on test split (for slice analysis reference)
    test_float = test_images.astype(np.float32) / 255.0
    test_brightness = test_float.mean(axis=(1, 2, 3))
    test_contrast = test_float.std(axis=(1, 2, 3))

    # 5. Class counts per split
    def _counts(labels: np.ndarray) -> dict[str, int]:
        vals = np.bincount(labels, minlength=len(CIFAR10_CLASSES))
        return {CIFAR10_CLASSES[i]: int(vals[i]) for i in range(len(CIFAR10_CLASSES))}

    class_counts = {
        "train": _counts(train_labels[train_indices]),
        "val": _counts(train_labels[val_indices]),
        "test": _counts(test_labels),
    }

    report: dict[str, Any] = {
        "dataset_name": "CIFAR-10",
        "image_shape": [32, 32, 3],
        "dtype": str(train_images.dtype),
        "num_classes": len(CIFAR10_CLASSES),
        "classes": CIFAR10_CLASSES,
        "splits": {
            "train": int(len(train_indices)),
            "val": int(len(val_indices)),
            "test": int(len(test_images)),
            "official_train_total": int(len(train_images)),
        },
        "class_counts": class_counts,
        "integrity_checks": {
            "train_bad_shape_count": train_bad_shape,
            "test_bad_shape_count": test_bad_shape,
            "train_nan_or_inf_count": train_nan_inf,
            "test_nan_or_inf_count": test_nan_inf,
            "train_invalid_or_missing_labels": train_missing_labels,
            "test_invalid_or_missing_labels": test_missing_labels,
            "train_constant_blank_images": train_constant,
            "test_constant_blank_images": test_constant,
            "train_internal_exact_duplicates": int(train_internal_dups),
            "test_internal_exact_duplicates": int(test_internal_dups),
            "train_val_exact_overlap": int(train_val_overlap),
            "train_test_exact_overlap": int(train_test_overlap),
        },
        "train_split_normalization": {
            "mean": [round(x, 6) for x in channel_mean],
            "std": [round(x, 6) for x in channel_std],
        },
        "test_image_stats": {
            "brightness_mean": round(float(test_brightness.mean()), 4),
            "brightness_std": round(float(test_brightness.std()), 4),
            "brightness_quantiles_33_66": [
                round(float(np.quantile(test_brightness, 1 / 3)), 4),
                round(float(np.quantile(test_brightness, 2 / 3)), 4),
            ],
            "contrast_mean": round(float(test_contrast.mean()), 4),
            "contrast_std": round(float(test_contrast.std()), 4),
            "contrast_quantiles_33_66": [
                round(float(np.quantile(test_contrast, 1 / 3)), 4),
                round(float(np.quantile(test_contrast, 2 / 3)), 4),
            ],
        },
        "per_class_mean_brightness_train": {
            CIFAR10_CLASSES[i]: round(float(split_train_imgs[train_labels[train_indices] == i].mean()), 4)
            for i in range(len(CIFAR10_CLASSES))
        },
    }

    ensure_dirs()
    save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def create_stratified_splits(
    train_targets: list[int] | np.ndarray,
    val_size: int = VAL_SIZE,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Create reproducible stratified train/val indices BEFORE fitting any preprocessing."""
    targets = np.asarray(train_targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))
    return train_idx, val_idx


def stratified_subset(
    indices: np.ndarray,
    targets: np.ndarray,
    max_samples: int | None,
    seed: int = SEED,
) -> np.ndarray:
    """Optionally take a class-balanced stratified subset of indices."""
    if max_samples is None or max_samples >= len(indices):
        return indices
    subset_targets = targets[indices]
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=seed)
    chosen_rel, _ = next(splitter.split(np.zeros(len(indices)), subset_targets))
    return indices[chosen_rel]


def build_transforms(
    input_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train (augmented) and eval (deterministic) transforms."""
    if input_size == 32:
        train_ops = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
        eval_ops = [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    else:
        train_ops = [
            transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
        eval_ops = [
            transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def get_normalization_stats(
    norm_type: str,
    train_norm_stats: dict[str, list[float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return (mean, std) tuple for the requested normalization strategy."""
    if norm_type == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if norm_type == "train_split":
        return tuple(train_norm_stats["mean"]), tuple(train_norm_stats["std"])  # type: ignore[return-value]
    raise ValueError(f"Unknown normalization type: {norm_type!r}")


class TransformSubset(Dataset):
    """Wrap a base CIFAR-10 dataset + index list with a specific transform."""

    def __init__(self, base_dataset: datasets.CIFAR10, indices: np.ndarray | list[int], transform: transforms.Compose) -> None:
        self.base_dataset = base_dataset
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        raw_idx = int(self.indices[idx])
        image, label = self.base_dataset[raw_idx]
        return self.transform(image), int(label)


def build_dataloaders(
    train_ds: datasets.CIFAR10,
    test_ds: datasets.CIFAR10,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    input_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int = 128,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, and test DataLoaders with strict train-only augmentation."""
    train_tf, eval_tf = build_transforms(input_size, mean, std)
    train_subset = TransformSubset(train_ds, train_indices, train_tf)
    val_subset = TransformSubset(train_ds, val_indices, eval_tf)
    test_subset = TransformSubset(test_ds, test_indices, eval_tf)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader


def export_sample_images(
    test_ds: datasets.CIFAR10,
    per_class: int = 2,
    output_dir: Path = SAMPLES_DIR,
) -> list[dict[str, Any]]:
    """Export crisp upscaled CIFAR-10 test samples for one-click testing in the Flask UI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale samples if regenerating
    for old_file in output_dir.glob("sample_*.png"):
        old_file.unlink()

    targets = np.asarray(test_ds.targets)
    manifest: list[dict[str, Any]] = []
    for class_idx, class_name in enumerate(CIFAR10_CLASSES):
        candidates = np.where(targets == class_idx)[0][:per_class]
        for slot, raw_idx in enumerate(candidates):
            img_arr = test_ds.data[int(raw_idx)]
            pil_img = Image.fromarray(img_arr, mode="RGB")
            # Save at crisp 160x160 for UI display while keeping original appearance
            display_img = pil_img.resize((160, 160), Image.Resampling.NEAREST)
            filename = f"sample_{class_name}_{slot + 1}.png"
            display_img.save(output_dir / filename)
            manifest.append(
                {
                    "id": f"{class_name}_{slot + 1}",
                    "filename": filename,
                    "url": f"/static/samples/{filename}",
                    "true_label": class_name,
                    "true_class_idx": class_idx,
                    "test_index": int(raw_idx),
                }
            )

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
