"""End-to-end training, benchmarking, and evaluation CLI for CIFAR-10 classifiers.

Example usage:
    python -m src.train --epochs 6 --max-train 12000 --max-test 3000
    python -m src.train --epochs 15 --full
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import (
    CIFAR10_CLASSES,
    MODEL_SPECS,
    MODELS_DIR,
    REGISTRY_PATH,
    REPORTS_DIR,
    SEED,
    VAL_SIZE,
    ensure_dirs,
)
from .data import (
    build_dataloaders,
    create_stratified_splits,
    export_sample_images,
    get_normalization_stats,
    load_raw_cifar10,
    run_data_audit,
    set_seed,
    stratified_subset,
)
from .evaluate import (
    evaluate_naive_baseline,
    evaluate_predictions,
    measure_inference_latency_ms,
    plot_calibration_curves,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_gradcam_showcase,
    plot_misclassified_gallery,
    plot_model_comparison,
    plot_sample_grid,
    plot_slice_analysis,
    plot_training_curves,
    predict_loader,
    save_full_metrics_report,
)
from .models import build_model, count_parameters


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        bs = labels.size(0)
        running_loss += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += bs
    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        running_loss += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += bs
    return running_loss / max(total, 1), correct / max(total, 1)


def train_model(
    model_id: str,
    train_ds,
    test_ds,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    train_norm_stats: dict[str, list[float]],
    epochs: int,
    batch_size: int,
    device: torch.device,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Train one model architecture, checkpoint best validation state, and evaluate on test set."""
    spec = MODEL_SPECS[model_id]
    input_size = int(spec["input_size"])
    mean, std = get_normalization_stats(spec["normalization"], train_norm_stats)

    print(f"\n{'=' * 66}")
    print(f"Training: {spec['display_name']} | input={input_size}x{input_size} | epochs={epochs} | device={device}")
    print(f"{'=' * 66}")

    set_seed(SEED)
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds=train_ds,
        test_ds=test_ds,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        input_size=input_size,
        mean=mean,
        std=std,
        batch_size=batch_size,
        num_workers=0,
    )

    model = build_model(model_id, num_classes=len(CIFAR10_CLASSES), pretrained=pretrained).to(device)
    params_info = count_parameters(model)

    lr = 3e-3 if model_id == "custom_cnn" else 1e-3
    weight_decay = 1e-3 if model_id == "custom_cnn" else 5e-4
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_val_acc = -1.0
    ckpt_path = MODELS_DIR / f"{model_id}.pt"
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_loss_acc(model, val_loader, criterion, device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "lr": round(current_lr, 6),
                "duration_sec": round(ep_sec, 2),
            }
        )
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            marker = " *BEST*"
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} acc={train_acc*100:.2f}% "
            f"| val_loss={val_loss:.4f} acc={val_acc*100:.2f}% | {ep_sec:.1f}s{marker}",
            flush=True,
        )
    train_time_sec = round(time.perf_counter() - t_start, 2)

    # Load best validation checkpoint for unbiased test evaluation
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    y_true, y_pred, y_prob = predict_loader(model, test_loader, device)
    test_images = np.asarray(test_ds.data)[test_indices]
    metrics = evaluate_predictions(y_true, y_pred, y_prob, test_images, seed=SEED)
    latency_ms = measure_inference_latency_ms(model, input_size=input_size, device=device, runs=25)
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    print(
        f"  -> Test Accuracy: {metrics['accuracy']*100:.2f}% "
        f"(95% CI {metrics['accuracy_ci95']['low']*100:.2f}-{metrics['accuracy_ci95']['high']*100:.2f}%) | "
        f"Macro-F1: {metrics['macro_f1']*100:.2f}% | Size: {size_mb:.2f} MB | Latency: {latency_ms:.2f} ms",
        flush=True,
    )

    return {
        "model_id": model_id,
        "checkpoint_file": ckpt_path.name,
        "display_name": spec["display_name"],
        "short_name": spec["short_name"],
        "family": spec["family"],
        "architecture": spec["architecture"],
        "input_size": input_size,
        "normalization_type": spec["normalization"],
        "normalization_mean": list(mean),
        "normalization_std": list(std),
        "best_val_acc": round(float(best_val_acc), 4),
        "total_params": params_info["total"],
        "trainable_params": params_info["trainable"],
        "model_size_mb": size_mb,
        "train_time_sec": train_time_sec,
        "latency_ms": latency_ms,
        "metrics": metrics,
        "history": history,
        "_eval_artifacts": {
            "model": model.cpu(),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "test_images": test_images,
            "mean": mean,
            "std": std,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare CIFAR-10 image classifiers.")
    parser.add_argument("--epochs-cnn", type=int, default=10, help="Epochs for Custom CNN from scratch.")
    parser.add_argument("--epochs-tl", type=int, default=4, help="Epochs for Transfer Learning models.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--max-train", type=int, default=4000, help="Stratified train subset size (ignored with --full).")
    parser.add_argument("--max-val", type=int, default=1000, help="Stratified val subset size (ignored with --full).")
    parser.add_argument("--max-test", type=int, default=2000, help="Stratified test subset size (ignored with --full).")
    parser.add_argument("--full", action="store_true", help="Train on full 45k train / 5k val / 10k test split.")
    parser.add_argument("--models", nargs="+", default=["custom_cnn", "resnet18", "mobilenet_v2"], choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights (offline/testing).")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    set_seed(args.seed)

    # Use up to available CPU threads efficiently if running on CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | PyTorch {torch.__version__}", flush=True)

    train_ds, test_ds = load_raw_cifar10(download=True)
    full_train_idx, full_val_idx = create_stratified_splits(train_ds.targets, val_size=VAL_SIZE, seed=args.seed)

    # Audit full official dataset + strict split before any preprocessing
    eda_report = run_data_audit(train_ds, test_ds, full_train_idx, full_val_idx)
    train_norm_stats = eda_report["train_split_normalization"]
    print(
        f"Data audit complete: train/val overlap={eda_report['integrity_checks']['train_val_exact_overlap']}, "
        f"train/test overlap={eda_report['integrity_checks']['train_test_exact_overlap']}, "
        f"train RGB mean={train_norm_stats['mean']}",
        flush=True,
    )

    # Export EDA visuals & interactive UI samples
    plot_class_distribution(eda_report, REPORTS_DIR / "class_distribution.png")
    plot_sample_grid(test_ds, REPORTS_DIR / "sample_grid.png")
    sample_manifest = export_sample_images(test_ds, per_class=2)
    print(f"Exported {len(sample_manifest)} UI test samples to static/samples/", flush=True)

    # Select split indices
    train_targets = np.asarray(train_ds.targets)
    test_targets = np.asarray(test_ds.targets)
    if args.full:
        train_idx = full_train_idx
        val_idx = full_val_idx
        test_idx = np.arange(len(test_ds))
    else:
        train_idx = stratified_subset(full_train_idx, train_targets, args.max_train, seed=args.seed)
        val_idx = stratified_subset(full_val_idx, train_targets, args.max_val, seed=args.seed)
        test_idx = stratified_subset(np.arange(len(test_ds)), test_targets, args.max_test, seed=args.seed)

    split_info = {
        "mode": "full" if args.full else "stratified_subset",
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "seed": int(args.seed),
    }
    print(f"Active splits: {split_info}", flush=True)

    # Naive baseline on the exact same test subset
    y_true_baseline = test_targets[test_idx]
    test_images_subset = np.asarray(test_ds.data)[test_idx]
    model_results: dict[str, dict[str, Any]] = {
        "naive_baseline": evaluate_naive_baseline(y_true_baseline, test_images_subset, seed=args.seed),
    }
    histories: dict[str, list[dict[str, float]]] = {}
    eval_cache: dict[str, dict[str, Any]] = {}
    registry_models: dict[str, dict[str, Any]] = {}

    for model_id in args.models:
        ep = args.epochs_cnn if model_id == "custom_cnn" else args.epochs_tl
        res = train_model(
            model_id=model_id,
            train_ds=train_ds,
            test_ds=test_ds,
            train_indices=train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
            train_norm_stats=train_norm_stats,
            epochs=ep,
            batch_size=args.batch_size,
            device=device,
            pretrained=not args.no_pretrained,
        )
        artifacts = res.pop("_eval_artifacts")
        histories[model_id] = res.pop("history")
        eval_cache[model_id] = artifacts
        model_results[model_id] = res

        registry_models[model_id] = {
            "display_name": res["display_name"],
            "short_name": res["short_name"],
            "family": res["family"],
            "architecture": res["architecture"],
            "checkpoint_file": res["checkpoint_file"],
            "input_size": res["input_size"],
            "normalization_type": res["normalization_type"],
            "normalization_mean": res["normalization_mean"],
            "normalization_std": res["normalization_std"],
            "test_accuracy": res["metrics"]["accuracy"],
            "macro_f1": res["metrics"]["macro_f1"],
            "total_params": res["total_params"],
            "model_size_mb": res["model_size_mb"],
            "latency_ms": res["latency_ms"],
        }

        plot_confusion_matrix(
            np.asarray(res["metrics"]["confusion_matrix"]),
            title=f"Confusion Matrix — {res['display_name']} (Acc: {res['metrics']['accuracy']*100:.2f}%)",
            out_path=REPORTS_DIR / f"cm_{model_id}.png",
        )

    # Select best trained model by Macro-F1 (tie-break by Accuracy)
    candidates = [(k, v) for k, v in model_results.items() if k != "naive_baseline"]
    best_model_id = max(
        candidates,
        key=lambda kv: (kv[1]["metrics"]["macro_f1"], kv[1]["metrics"]["accuracy"]),
    )[0]
    best_meta = model_results[best_model_id]
    best_art = eval_cache[best_model_id]
    print(f"\nBest model selected: {best_meta['display_name']} (Acc={best_meta['metrics']['accuracy']*100:.2f}%, Macro-F1={best_meta['metrics']['macro_f1']*100:.2f}%)", flush=True)

    # Save registry
    registry = {
        "best_model": best_model_id,
        "split_info": split_info,
        "classes": CIFAR10_CLASSES,
        "models": registry_models,
    }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    # Generate comparison & diagnostic charts
    plot_training_curves(histories, REPORTS_DIR / "training_curves.png")
    plot_model_comparison(model_results, REPORTS_DIR / "model_comparison.png")
    plot_calibration_curves(model_results, REPORTS_DIR / "calibration_curves.png")
    plot_slice_analysis(best_meta["display_name"], best_meta["metrics"]["slices"], REPORTS_DIR / "slice_analysis.png")
    plot_misclassified_gallery(
        best_art["test_images"],
        best_art["y_true"],
        best_art["y_pred"],
        best_art["y_prob"],
        best_meta["display_name"],
        REPORTS_DIR / "misclassified_gallery.png",
    )
    plot_gradcam_showcase(
        best_art["model"],
        best_model_id,
        best_meta["input_size"],
        best_art["mean"],
        best_art["std"],
        best_art["test_images"],
        best_art["y_true"],
        best_art["y_pred"],
        torch.device("cpu"),
        REPORTS_DIR / "gradcam_showcase.png",
        count=6,
    )

    save_full_metrics_report(best_model_id, split_info, model_results, histories)
    print(f"\nSaved registry -> {REGISTRY_PATH}")
    print(f"Saved metrics  -> {REPORTS_DIR / 'metrics.json'}")
    print(f"Saved CSV      -> {REPORTS_DIR / 'model_comparison.csv'}")
    print("Training & evaluation pipeline finished successfully!", flush=True)


if __name__ == "__main__":
    main()
