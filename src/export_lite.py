"""Export trained PyTorch CIFAR-10 checkpoints to BN-folded float16 NPZ bundles.

Used by the lightweight pure-NumPy runtime (`src/lite_predictor.py`) so the Flask
app can deploy cleanly to Vercel Serverless Functions (< 100 MB unzipped, well under
Vercel's 250 MB limit) without bundling PyTorch, torchvision, or matplotlib.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import CIFAR10_CLASSES, MODELS_DIR, REGISTRY_PATH
from .models import build_model


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fold Conv2d + BatchNorm2d parameters into a single (weight, bias) pair."""
    w = conv.weight.detach().double()
    if conv.bias is not None:
        b = conv.bias.detach().double()
    else:
        b = torch.zeros(conv.out_channels, dtype=torch.float64)

    gamma = bn.weight.detach().double()
    beta = bn.bias.detach().double()
    mean = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    eps = float(bn.eps)

    inv_std = gamma / torch.sqrt(var + eps)
    w_folded = w * inv_std.reshape(-1, 1, 1, 1)
    b_folded = (b - mean) * inv_std + beta
    return w_folded.float().numpy(), b_folded.float().numpy()


def _save_fp16(path: Path, tensors: dict[str, np.ndarray]) -> float:
    compressed = {k: v.astype(np.float16) for k, v in tensors.items()}
    np.savez_compressed(path, **compressed)
    return round(path.stat().st_size / (1024 * 1024), 2)


def export_custom_cnn(model: nn.Module, out_path: Path) -> float:
    tensors: dict[str, np.ndarray] = {}

    w, b = fold_conv_bn(model.stem.block[0], model.stem.block[1])
    tensors["stem_w"] = w
    tensors["stem_b"] = b

    for s_idx, stage_name in enumerate(("stage1", "stage2", "stage3"), start=1):
        blk = getattr(model, stage_name)[0]
        w1, b1 = fold_conv_bn(blk.conv1, blk.bn1)
        w2, b2 = fold_conv_bn(blk.conv2, blk.bn2)
        tensors[f"s{s_idx}_w1"], tensors[f"s{s_idx}_b1"] = w1, b1
        tensors[f"s{s_idx}_w2"], tensors[f"s{s_idx}_b2"] = w2, b2
        if isinstance(blk.shortcut, nn.Sequential):
            ws, bs = fold_conv_bn(blk.shortcut[0], blk.shortcut[1])
            tensors[f"s{s_idx}_ws"], tensors[f"s{s_idx}_bs"] = ws, bs

    fc = model.classifier[2]
    tensors["fc_w"] = fc.weight.detach().float().numpy()
    tensors["fc_b"] = fc.bias.detach().float().numpy()
    return _save_fp16(out_path, tensors)


def export_resnet18(model: nn.Module, out_path: Path) -> float:
    tensors: dict[str, np.ndarray] = {}

    w, b = fold_conv_bn(model.conv1, model.bn1)
    tensors["conv1_w"], tensors["conv1_b"] = w, b

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for b_idx, blk in enumerate(layer):
            prefix = f"{layer_name}_{b_idx}"
            w1, b1 = fold_conv_bn(blk.conv1, blk.bn1)
            w2, b2 = fold_conv_bn(blk.conv2, blk.bn2)
            tensors[f"{prefix}_w1"], tensors[f"{prefix}_b1"] = w1, b1
            tensors[f"{prefix}_w2"], tensors[f"{prefix}_b2"] = w2, b2
            if blk.downsample is not None:
                ws, bs = fold_conv_bn(blk.downsample[0], blk.downsample[1])
                tensors[f"{prefix}_ws"], tensors[f"{prefix}_bs"] = ws, bs

    fc = model.fc[1]
    tensors["fc_w"] = fc.weight.detach().float().numpy()
    tensors["fc_b"] = fc.bias.detach().float().numpy()
    return _save_fp16(out_path, tensors)


def export_mobilenet_v2(model: nn.Module, out_path: Path) -> float:
    tensors: dict[str, np.ndarray] = {}

    # features[0]: Conv2dNormActivation (3x3, stride=2)
    w, b = fold_conv_bn(model.features[0][0], model.features[0][1])
    tensors["f0_w"], tensors["f0_b"] = w, b

    # features[1..17]: InvertedResidual blocks
    meta_blocks: list[list[int]] = []
    for i in range(1, 18):
        blk = model.features[i]
        conv_seq = blk.conv
        stride = int(blk.stride)
        use_res = 1 if blk.use_res_connect else 0
        has_expand = 1 if len(conv_seq) == 4 else 0
        meta_blocks.append([stride, use_res, has_expand])

        if has_expand:
            ew, eb = fold_conv_bn(conv_seq[0][0], conv_seq[0][1])
            dw, db = fold_conv_bn(conv_seq[1][0], conv_seq[1][1])
            pw, pb = fold_conv_bn(conv_seq[2], conv_seq[3])
            tensors[f"b{i}_ew"], tensors[f"b{i}_eb"] = ew, eb
        else:
            dw, db = fold_conv_bn(conv_seq[0][0], conv_seq[0][1])
            pw, pb = fold_conv_bn(conv_seq[1], conv_seq[2])
        tensors[f"b{i}_dw"], tensors[f"b{i}_db"] = dw, db
        tensors[f"b{i}_pw"], tensors[f"b{i}_pb"] = pw, pb

    tensors["meta_blocks"] = np.asarray(meta_blocks, dtype=np.float16)

    # features[18]: final 1x1 Conv2dNormActivation
    w, b = fold_conv_bn(model.features[18][0], model.features[18][1])
    tensors["f18_w"], tensors["f18_b"] = w, b

    fc = model.classifier[1]
    tensors["fc_w"] = fc.weight.detach().float().numpy()
    tensors["fc_b"] = fc.bias.detach().float().numpy()
    return _save_fp16(out_path, tensors)


def export_all() -> None:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    exporters = {
        "custom_cnn": export_custom_cnn,
        "resnet18": export_resnet18,
        "mobilenet_v2": export_mobilenet_v2,
    }

    for model_id, meta in registry.get("models", {}).items():
        ckpt_path = MODELS_DIR / meta["checkpoint_file"]
        model = build_model(model_id, num_classes=len(CIFAR10_CLASSES), pretrained=False)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()

        lite_name = f"{model_id}_fp16.npz"
        lite_path = MODELS_DIR / lite_name
        size_mb = exporters[model_id](model, lite_path)
        meta["lite_file"] = lite_name
        meta["lite_size_mb"] = size_mb
        print(f"Exported {model_id:13s} -> {lite_path.name} ({size_mb:.2f} MB)")

    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"Updated registry -> {REGISTRY_PATH}")


if __name__ == "__main__":
    export_all()
