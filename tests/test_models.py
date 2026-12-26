"""Unit tests for CIFAR-10 models, Grad-CAM, and data splitting."""

from __future__ import annotations

import numpy as np
import torch

from src.config import NUM_CLASSES
from src.data import create_stratified_splits, stratified_subset
from src.gradcam import GradCAM
from src.models import build_model, count_parameters, get_gradcam_target_layer


def test_stratified_split_no_overlap_and_balanced():
    targets = np.repeat(np.arange(NUM_CLASSES), 20)
    train_idx, val_idx = create_stratified_splits(targets, val_size=50, seed=42)
    assert len(train_idx) == 150
    assert len(val_idx) == 50
    assert len(set(train_idx).intersection(set(val_idx))) == 0
    val_counts = np.bincount(targets[val_idx], minlength=NUM_CLASSES)
    assert np.all(val_counts == 5)


def test_stratified_subset_preserves_balance():
    targets = np.repeat(np.arange(NUM_CLASSES), 10)
    idx = np.arange(len(targets))
    sub = stratified_subset(idx, targets, max_samples=40, seed=42)
    assert len(sub) == 40
    assert np.all(np.bincount(targets[sub], minlength=NUM_CLASSES) == 4)


def test_model_forward_shapes_and_params():
    configs = [
        ("custom_cnn", 32),
        ("resnet18", 64),
        ("mobilenet_v2", 64),
    ]
    for name, size in configs:
        model = build_model(name, num_classes=NUM_CLASSES, pretrained=False)
        model.eval()
        x = torch.randn(2, 3, size, size)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, NUM_CLASSES), f"{name} returned {out.shape}"
        params = count_parameters(model)
        assert params["total"] > 0 and params["trainable"] > 0


def test_gradcam_generates_normalized_heatmap():
    for name, size in (("custom_cnn", 32), ("resnet18", 64), ("mobilenet_v2", 64)):
        model = build_model(name, num_classes=NUM_CLASSES, pretrained=False)
        layer = get_gradcam_target_layer(model, name)
        cam = GradCAM(model, layer)
        x = torch.randn(1, 3, size, size)
        heatmap, pred_idx, logits = cam.generate(x)
        assert heatmap.shape == (size, size)
        assert float(heatmap.min()) >= 0.0
        assert float(heatmap.max()) <= 1.0001
        assert 0 <= pred_idx < NUM_CLASSES
        assert logits.shape == (1, NUM_CLASSES)
