"""Comprehensive evaluation, statistical CIs, slice analysis, and matplotlib reports."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import (
    CIFAR10_CLASSES,
    COMPARISON_CSV_PATH,
    METRICS_PATH,
    MODEL_SPECS,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    ensure_dirs,
)
from .gradcam import GradCAM, render_gradcam_images
from .models import get_gradcam_target_layer


# Plot palette tuned for clean light report cards / dark dashboard readability
PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#1e293b",
        "savefig.facecolor": "#0f172a",
        "savefig.edgecolor": "#0f172a",
        "font.size": 10,
    }
)


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, y_prob) arrays over a DataLoader."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.numpy())
    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = y_prob.argmax(axis=1)
    return y_true, y_pred, y_prob


def measure_inference_latency_ms(
    model: torch.nn.Module,
    input_size: int,
    device: torch.device,
    runs: int = 30,
) -> float:
    """Measure average single-image inference latency in milliseconds (CPU/GPU)."""
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000.0
    return round(elapsed / runs, 3)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 600,
    alpha: float = 0.05,
    seed: int = SEED,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for a classification metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])
    low = float(np.quantile(scores, alpha / 2))
    high = float(np.quantile(scores, 1 - alpha / 2))
    return {"low": round(low, 4), "high": round(high, 4)}


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability curve bins."""
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append({"bin_center": round((lo + hi) / 2, 3), "confidence": None, "accuracy": None, "count": 0})
            continue
        bin_conf = float(confidences[mask].mean())
        bin_acc = float(accuracies[mask].mean())
        ece += (count / n) * abs(bin_acc - bin_conf)
        bins.append(
            {
                "bin_center": round((lo + hi) / 2, 3),
                "confidence": round(bin_conf, 4),
                "accuracy": round(bin_acc, 4),
                "count": count,
            }
        )
    return round(float(ece), 4), bins


def slice_error_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_images: np.ndarray,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate accuracy & macro-F1 across brightness and contrast tertiles."""
    imgs = test_images.astype(np.float32) / 255.0
    brightness = imgs.mean(axis=(1, 2, 3))
    contrast = imgs.std(axis=(1, 2, 3))

    def _analyze(feature: np.ndarray, labels: tuple[str, str, str]) -> list[dict[str, Any]]:
        q1, q2 = np.quantile(feature, [1 / 3, 2 / 3])
        masks = [
            (labels[0], feature <= q1),
            (labels[1], (feature > q1) & (feature <= q2)),
            (labels[2], feature > q2),
        ]
        rows = []
        for name, mask in masks:
            yt, yp = y_true[mask], y_pred[mask]
            _, _, f1_macro, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
            rows.append(
                {
                    "slice": name,
                    "count": int(mask.sum()),
                    "accuracy": round(float(accuracy_score(yt, yp)), 4),
                    "macro_f1": round(float(f1_macro), 4),
                }
            )
        return rows

    return {
        "brightness": _analyze(brightness, ("Dark (Q1)", "Medium (Q2)", "Bright (Q3)")),
        "contrast": _analyze(contrast, ("Low Contrast (Q1)", "Medium Contrast (Q2)", "High Contrast (Q3)")),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    test_images: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute full suite of classification metrics, CIs, calibration, and slices."""
    acc = float(accuracy_score(y_true, y_pred))
    top3 = float(top_k_accuracy_score(y_true, y_prob, k=3, labels=np.arange(len(CIFAR10_CLASSES))))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    ll = float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=np.arange(len(CIFAR10_CLASSES))))
    ece, cal_bins = expected_calibration_error(y_true, y_prob, n_bins=10)

    acc_ci = bootstrap_ci(y_true, y_pred, accuracy_score, seed=seed)
    f1_ci = bootstrap_ci(
        y_true,
        y_pred,
        lambda yt, yp: precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)[2],
        seed=seed,
    )

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(CIFAR10_CLASSES)), zero_division=0
    )
    per_class = [
        {
            "class_name": CIFAR10_CLASSES[i],
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i in range(len(CIFAR10_CLASSES))
    ]

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CIFAR10_CLASSES)))

    # Top confused class pairs (off-diagonal)
    pairs = []
    for i in range(len(CIFAR10_CLASSES)):
        for j in range(len(CIFAR10_CLASSES)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_class": CIFAR10_CLASSES[i],
                        "predicted_class": CIFAR10_CLASSES[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "accuracy": round(acc, 4),
        "accuracy_ci95": acc_ci,
        "top3_accuracy": round(top3, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "macro_f1_ci95": f1_ci,
        "weighted_precision": round(float(p_weighted), 4),
        "weighted_recall": round(float(r_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "log_loss": round(ll, 4),
        "ece": ece,
        "calibration_bins": cal_bins,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confusions": pairs[:8],
        "slices": slice_error_analysis(y_true, y_pred, test_images),
    }


def evaluate_naive_baseline(y_true: np.ndarray, test_images: np.ndarray, seed: int = SEED) -> dict[str, Any]:
    """Compute uniform random baseline on the exact same test set (CIFAR-10 is balanced)."""
    rng = np.random.default_rng(seed)
    n_classes = len(CIFAR10_CLASSES)
    y_prob = np.full((len(y_true), n_classes), 1.0 / n_classes, dtype=np.float32)
    y_pred = rng.integers(0, n_classes, size=len(y_true))
    metrics = evaluate_predictions(y_true, y_pred, y_prob, test_images, seed=seed)
    return {
        "display_name": "Naive Random Baseline",
        "short_name": "Naive Baseline",
        "family": "Baseline",
        "architecture": "Uniform random class prediction (balanced prior)",
        "total_params": 0,
        "trainable_params": 0,
        "model_size_mb": 0.0,
        "train_time_sec": 0.0,
        "latency_ms": 0.0,
        "metrics": metrics,
    }


def plot_class_distribution(eda_report: dict[str, Any], out_path: Path) -> None:
    counts = eda_report["class_counts"]
    classes = CIFAR10_CLASSES
    train_vals = [counts["train"][c] for c in classes]
    val_vals = [counts["val"][c] for c in classes]
    test_vals = [counts["test"][c] for c in classes]

    x = np.arange(len(classes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - w, train_vals, width=w, label="Train", color="#3b82f6")
    ax.bar(x, val_vals, width=w, label="Validation", color="#10b981")
    ax.bar(x + w, test_vals, width=w, label="Test", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_ylabel("Image Count")
    ax.set_title("CIFAR-10 Stratified Split Class Distribution", fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_grid(test_ds: datasets.CIFAR10, out_path: Path) -> None:
    targets = np.asarray(test_ds.targets)
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.8))
    for i, ax in enumerate(axes.flat):
        idx = int(np.where(targets == i)[0][0])
        ax.imshow(test_ds.data[idx])
        ax.set_title(CIFAR10_CLASSES[i], fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Representative Samples from Each CIFAR-10 Class", fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(histories: dict[str, list[dict[str, float]]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for idx, (model_id, hist) in enumerate(histories.items()):
        if not hist:
            continue
        color = PALETTE[idx % len(PALETTE)]
        label = MODEL_SPECS[model_id]["short_name"]
        epochs = [h["epoch"] for h in hist]
        ax1.plot(epochs, [h["train_loss"] for h in hist], linestyle="--", color=color, alpha=0.75, label=f"{label} (train)")
        ax1.plot(epochs, [h["val_loss"] for h in hist], linestyle="-", marker="o", markersize=4, color=color, label=f"{label} (val)")
        ax2.plot(epochs, [h["val_acc"] * 100 for h in hist], marker="o", markersize=4, color=color, label=f"{label} (val)")
        ax2.plot(epochs, [h["train_acc"] * 100 for h in hist], linestyle="--", color=color, alpha=0.6)

    ax1.set_title("Cross-Entropy Loss (Train vs Val)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.35)
    ax1.legend(fontsize=8, frameon=False)

    ax2.set_title("Accuracy (%) — Solid: Val, Dashed: Train", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(alpha=0.35)
    ax2.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(model_results: dict[str, dict[str, Any]], out_path: Path) -> None:
    names = [m["short_name"] for m in model_results.values()]
    accs = [m["metrics"]["accuracy"] * 100 for m in model_results.values()]
    acc_err_lo = [m["metrics"]["accuracy"] * 100 - m["metrics"]["accuracy_ci95"]["low"] * 100 for m in model_results.values()]
    acc_err_hi = [m["metrics"]["accuracy_ci95"]["high"] * 100 - m["metrics"]["accuracy"] * 100 for m in model_results.values()]
    f1s = [m["metrics"]["macro_f1"] * 100 for m in model_results.values()]

    x = np.arange(len(names))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax1.bar(x - w / 2, accs, w, yerr=[acc_err_lo, acc_err_hi], capsize=4, label="Top-1 Accuracy (95% CI)", color="#3b82f6")
    ax1.bar(x + w / 2, f1s, w, label="Macro F1-Score", color="#10b981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Test Performance Comparison (Held-Out Set)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8)
    for i, v in enumerate(accs):
        ax1.text(i - w / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    # Latency vs Accuracy scatter (exclude naive 0-latency baseline)
    for idx, m in enumerate(model_results.values()):
        if m["total_params"] == 0:
            continue
        size = max(80, min(650, m["model_size_mb"] * 18 + 80))
        ax2.scatter(m["latency_ms"], m["metrics"]["accuracy"] * 100, s=size, color=PALETTE[idx % len(PALETTE)], alpha=0.9, edgecolors="#e2e8f0")
        if m["short_name"] == "ResNet18":
            xytext, ha, va = (-18, 2), "right", "center"
        elif m["short_name"] == "MobileNetV2":
            xytext, ha, va = (0, -24), "center", "top"
        else:
            xytext, ha, va = (12, 4), "left", "center"
        ax2.annotate(
            f"{m['short_name']}\n({m['model_size_mb']:.1f} MB)",
            (m["latency_ms"], m["metrics"]["accuracy"] * 100),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=8.5,
        )
    ax2.set_xlim(5.8, 16.5)
    ax2.set_ylim(49, 82.5)
    ax2.set_xlabel("CPU Inference Latency (ms / image)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Accuracy vs Latency Trade-off (Bubble = Disk Size)", fontweight="bold")
    ax2.grid(alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        ax=ax,
        cbar_kws={"label": "Row-Normalized Recall"},
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration_curves(model_results: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfectly calibrated")
    for idx, m in enumerate(model_results.values()):
        if m["total_params"] == 0:
            continue
        bins = [b for b in m["metrics"]["calibration_bins"] if b["count"] > 0]
        xs = [b["confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax.plot(xs, ys, marker="o", linewidth=2, color=PALETTE[idx % len(PALETTE)], label=f"{m['short_name']} (ECE={m['metrics']['ece']:.3f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Model Calibration)", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_slice_analysis(best_model_name: str, slices: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in (
        (axes[0], "brightness", "Accuracy by Image Brightness Tertile"),
        (axes[1], "contrast", "Accuracy by Image Contrast Tertile"),
    ):
        rows = slices[key]
        labels = [r["slice"] for r in rows]
        vals = [r["accuracy"] * 100 for r in rows]
        bars = ax.bar(labels, vals, color=["#38bdf8", "#818cf8", "#34d399"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.35)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"Slice-Based Error Analysis — {best_model_name}", fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_misclassified_gallery(
    test_images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    out_path: Path,
    max_items: int = 10,
) -> None:
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        return
    # Show highest-confidence mistakes (most informative failure modes)
    confidences = y_prob[wrong_idx].max(axis=1)
    selected = wrong_idx[np.argsort(confidences)[::-1][:max_items]]

    cols = 5
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 2.7 * rows))
    axes_flat = np.atleast_1d(axes).flat
    for ax in axes_flat:
        ax.axis("off")
    for ax, idx in zip(axes_flat, selected):
        ax.imshow(test_images[idx])
        t_lbl = CIFAR10_CLASSES[int(y_true[idx])]
        p_lbl = CIFAR10_CLASSES[int(y_pred[idx])]
        conf = float(y_prob[idx, y_pred[idx]]) * 100
        ax.set_title(f"T: {t_lbl}\nP: {p_lbl} ({conf:.0f}%)", color="#f87171", fontsize=8.5)
    fig.suptitle(f"Highest-Confidence Misclassifications — {title}", fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gradcam_showcase(
    model: torch.nn.Module,
    model_id: str,
    input_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    test_images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    device: torch.device,
    out_path: Path,
    count: int = 6,
) -> None:
    correct_idx = np.where(y_true == y_pred)[0][: count // 2]
    wrong_idx = np.where(y_true != y_pred)[0][: count - len(correct_idx)]
    chosen = np.concatenate([correct_idx, wrong_idx])
    if len(chosen) == 0:
        return

    tf = transforms.Compose(
        [
            transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    gradcam = GradCAM(model, get_gradcam_target_layer(model, model_id))

    fig, axes = plt.subplots(len(chosen), 3, figsize=(7.6, 2.25 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(chosen):
        rgb = Image.fromarray(test_images[int(idx)], mode="RGB")
        inp = tf(rgb).unsqueeze(0).to(device)
        heatmap, pred_idx, _ = gradcam.generate(inp)
        heat_img, over_img = render_gradcam_images(rgb, heatmap, alpha=0.45, output_size=192)
        orig_disp = rgb.resize((192, 192), Image.Resampling.NEAREST)

        is_ok = int(y_true[idx]) == pred_idx
        color = "#34d399" if is_ok else "#f87171"
        t_lbl = CIFAR10_CLASSES[int(y_true[idx])]
        p_lbl = CIFAR10_CLASSES[pred_idx]

        axes[row, 0].imshow(orig_disp)
        axes[row, 0].set_title(f"Original (T: {t_lbl})", fontsize=8.5)
        axes[row, 1].imshow(heat_img)
        axes[row, 1].set_title("Grad-CAM Heatmap", fontsize=8.5)
        axes[row, 2].imshow(over_img)
        axes[row, 2].set_title(f"Overlay (P: {p_lbl})", fontsize=8.5, color=color)
        for c in range(3):
            axes[row, c].axis("off")

    title = MODEL_SPECS[model_id]["display_name"]
    fig.suptitle(f"Grad-CAM Explainability — {title} (Correct & Error Cases)", fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_comparison_csv(model_results: dict[str, dict[str, Any]], out_path: Path = COMPARISON_CSV_PATH) -> None:
    rows = []
    for key, m in model_results.items():
        met = m["metrics"]
        rows.append(
            {
                "model_id": key,
                "model_name": m["display_name"],
                "family": m["family"],
                "accuracy": met["accuracy"],
                "acc_ci95_low": met["accuracy_ci95"]["low"],
                "acc_ci95_high": met["accuracy_ci95"]["high"],
                "top3_accuracy": met["top3_accuracy"],
                "macro_precision": met["macro_precision"],
                "macro_recall": met["macro_recall"],
                "macro_f1": met["macro_f1"],
                "weighted_f1": met["weighted_f1"],
                "log_loss": met["log_loss"],
                "ece": met["ece"],
                "total_params": m["total_params"],
                "trainable_params": m["trainable_params"],
                "model_size_mb": m["model_size_mb"],
                "latency_ms": m["latency_ms"],
                "train_time_sec": m["train_time_sec"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)


def save_full_metrics_report(
    best_model: str,
    split_info: dict[str, Any],
    model_results: dict[str, dict[str, Any]],
    histories: dict[str, list[dict[str, float]]],
    out_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    ensure_dirs()
    payload = {
        "best_model": best_model,
        "split_info": split_info,
        "models": model_results,
        "histories": histories,
        "plots": {
            "class_distribution": "/reports/class_distribution.png",
            "sample_grid": "/reports/sample_grid.png",
            "training_curves": "/reports/training_curves.png",
            "model_comparison": "/reports/model_comparison.png",
            "calibration_curves": "/reports/calibration_curves.png",
            "slice_analysis": "/reports/slice_analysis.png",
            "misclassified_gallery": "/reports/misclassified_gallery.png",
            "gradcam_showcase": "/reports/gradcam_showcase.png",
            "confusion_matrices": {
                k: f"/reports/cm_{k}.png" for k in model_results.keys() if k != "naive_baseline"
            },
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_comparison_csv(model_results)
    return payload
