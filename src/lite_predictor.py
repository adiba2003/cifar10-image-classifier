"""Pure-NumPy + Pillow inference engine for Vercel Serverless deployment.

Runs all three trained CIFAR-10 models (Custom CIFAR CNN, ResNet18, MobileNetV2)
from BN-folded float16 `.npz` weights with ZERO PyTorch, torchvision, or matplotlib
dependencies (~51 MB runtime libraries + ~26 MB weights total).

Also computes exact Class Activation Maps (CAM — mathematically identical to
Grad-CAM for Global-Average-Pool + Linear classifier heads) and renders overlays
using the Google Research Turbo colormap polynomial.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from .config import CIFAR10_CLASSES, CIFAR10_CLASS_EMOJIS, MODEL_SPECS, MODELS_DIR, REGISTRY_PATH


def _pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu6(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 6.0)


def _silu(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid * x
    clipped = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-clipped))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exps = np.exp(shifted)
    return exps / exps.sum()


def _conv2d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Fast vectorized 2D convolution on a single NCHW-dropped CHW tensor."""
    c_in, h, w_in = x.shape
    c_out, w_cin, kh, kw = w.shape
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")

    if kh == 1 and kw == 1 and padding == 0:
        # Pointwise 1x1 conv -> single BLAS matmul
        x_s = x[:, ::stride, ::stride]
        h_out, w_out = x_s.shape[1], x_s.shape[2]
        out = w.reshape(c_out, c_in) @ x_s.reshape(c_in, h_out * w_out)
        return (out + b[:, None]).reshape(c_out, h_out, w_out)

    windows = sliding_window_view(x, (kh, kw), axis=(1, 2))  # (C_in, H_p, W_p, kh, kw)
    windows = windows[:, ::stride, ::stride, :, :]
    h_out, w_out = windows.shape[1], windows.shape[2]
    # (C_in, kh, kw, H_out, W_out) -> (C_in*kh*kw, H_out*W_out)
    cols = windows.transpose(0, 3, 4, 1, 2).reshape(c_in * kh * kw, h_out * w_out)
    out = w.reshape(c_out, w_cin * kh * kw) @ cols
    return (out + b[:, None]).reshape(c_out, h_out, w_out)


def _depthwise_conv2d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: int = 1,
    padding: int = 1,
) -> np.ndarray:
    """Fast vectorized depthwise 2D convolution (groups == C_in)."""
    c, _, _ = x.shape
    _, _, kh, kw = w.shape
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    windows = sliding_window_view(x, (kh, kw), axis=(1, 2))
    windows = windows[:, ::stride, ::stride, :, :]  # (C, H_out, W_out, kh, kw)
    out = np.einsum("chwkl,ckl->chw", windows, w[:, 0, :, :], optimize=True)
    return out + b[:, None, None]


def _maxpool2d_3x3(x: np.ndarray, stride: int = 2, padding: int = 1) -> np.ndarray:
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant", constant_values=-np.inf)
    windows = sliding_window_view(x, (3, 3), axis=(1, 2))[:, ::stride, ::stride, :, :]
    return windows.max(axis=(3, 4))


def _turbo_colormap(t: np.ndarray) -> np.ndarray:
    """Approximate Google Research Turbo colormap for values t in [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    r = np.polyval([-4.73, 13.79, -11.34, 3.07, 0.13], t)
    g = np.polyval([0.16, 4.98, -11.61, 6.72, 0.09], t)
    b = np.polyval([-10.50, 21.66, -15.36, 3.55, 0.25], t)
    rgb = np.stack([r, g, b], axis=-1)
    # Use clean piecewise RGB interpolation matching matplotlib 'turbo' stops for fidelity
    stops = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0.18995, 0.07176, 0.23217],
            [0.27628, 0.42118, 0.89123],
            [0.15844, 0.73551, 0.92305],
            [0.19659, 0.94901, 0.59466],
            [0.64362, 0.98999, 0.23356],
            [0.93301, 0.81236, 0.22667],
            [0.95547, 0.38873, 0.08827],
            [0.47960, 0.01583, 0.01055],
        ],
        dtype=np.float32,
    )
    del rgb
    out = np.empty((*t.shape, 3), dtype=np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(t, stops, colors[:, ch])
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _compute_cam(feat: np.ndarray, fc_w: np.ndarray, class_idx: int) -> np.ndarray:
    """Exact Class Activation Map for GAP + Linear classifier heads."""
    # feat: (C, H, W), fc_w: (num_classes, C)
    cam = np.tensordot(fc_w[class_idx], feat, axes=(0, 0))
    cam = np.maximum(cam, 0.0).astype(np.float32)
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        return (cam - c_min) / (c_max - c_min)
    return np.zeros_like(cam, dtype=np.float32)


def _render_cam_images(
    original_rgb: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    output_size: int = 224,
) -> tuple[Image.Image, Image.Image]:
    base = original_rgb.convert("RGB").resize((output_size, output_size), Image.Resampling.BICUBIC)
    cam_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    cam_resized = Image.fromarray(cam_uint8, mode="L").resize((output_size, output_size), Image.Resampling.BICUBIC)
    cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0

    heat_rgb = _turbo_colormap(cam_norm)
    heatmap_img = Image.fromarray(heat_rgb, mode="RGB")

    base_arr = np.asarray(base, dtype=np.float32)
    blended = ((1.0 - alpha) * base_arr + alpha * heat_rgb.astype(np.float32)).clip(0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(blended, mode="RGB")
    return heatmap_img, overlay_img


def _forward_custom_cnn(x: np.ndarray, w: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    out = _silu(_conv2d(x, w["stem_w"], w["stem_b"], stride=1, padding=1))
    strides = (1, 2, 2)
    for idx, s in enumerate(strides, start=1):
        residual = out
        h = _silu(_conv2d(out, w[f"s{idx}_w1"], w[f"s{idx}_b1"], stride=s, padding=1))
        h = _conv2d(h, w[f"s{idx}_w2"], w[f"s{idx}_b2"], stride=1, padding=1)
        if f"s{idx}_ws" in w:
            residual = _conv2d(out, w[f"s{idx}_ws"], w[f"s{idx}_bs"], stride=s, padding=0)
        out = _silu(h + residual)

    feat = out
    pooled = feat.mean(axis=(1, 2))
    logits = w["fc_w"] @ pooled + w["fc_b"]
    return logits, feat


def _forward_resnet18(x: np.ndarray, w: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    out = _relu(_conv2d(x, w["conv1_w"], w["conv1_b"], stride=2, padding=3))
    out = _maxpool2d_3x3(out, stride=2, padding=1)

    stage_strides = (
        ("layer1", (1, 1)),
        ("layer2", (2, 1)),
        ("layer3", (2, 1)),
        ("layer4", (2, 1)),
    )
    for layer_name, strides in stage_strides:
        for b_idx, s in enumerate(strides):
            p = f"{layer_name}_{b_idx}"
            residual = out
            h = _relu(_conv2d(out, w[f"{p}_w1"], w[f"{p}_b1"], stride=s, padding=1))
            h = _conv2d(h, w[f"{p}_w2"], w[f"{p}_b2"], stride=1, padding=1)
            if f"{p}_ws" in w:
                residual = _conv2d(out, w[f"{p}_ws"], w[f"{p}_bs"], stride=s, padding=0)
            out = _relu(h + residual)

    feat = out
    pooled = feat.mean(axis=(1, 2))
    logits = w["fc_w"] @ pooled + w["fc_b"]
    return logits, feat


def _forward_mobilenet_v2(x: np.ndarray, w: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    out = _relu6(_conv2d(x, w["f0_w"], w["f0_b"], stride=2, padding=1))
    meta_blocks = w["meta_blocks"]
    for i in range(1, 18):
        stride = int(round(float(meta_blocks[i - 1, 0])))
        use_res = int(round(float(meta_blocks[i - 1, 1]))) == 1
        has_expand = int(round(float(meta_blocks[i - 1, 2]))) == 1

        h = out
        if has_expand:
            h = _relu6(_conv2d(h, w[f"b{i}_ew"], w[f"b{i}_eb"], stride=1, padding=0))
        h = _relu6(_depthwise_conv2d(h, w[f"b{i}_dw"], w[f"b{i}_db"], stride=stride, padding=1))
        h = _conv2d(h, w[f"b{i}_pw"], w[f"b{i}_pb"], stride=1, padding=0)
        out = out + h if use_res else h

    feat = _relu6(_conv2d(out, w["f18_w"], w["f18_b"], stride=1, padding=0))
    pooled = feat.mean(axis=(1, 2))
    logits = w["fc_w"] @ pooled + w["fc_b"]
    return logits, feat


_FORWARDS = {
    "custom_cnn": _forward_custom_cnn,
    "resnet18": _forward_resnet18,
    "mobilenet_v2": _forward_mobilenet_v2,
}


class LiteImageClassifierService:
    """Drop-in pure-NumPy inference service compatible with ImageClassifierService."""

    def __init__(self, registry_path: Path = REGISTRY_PATH, models_dir: Path = MODELS_DIR) -> None:
        self.registry_path = registry_path
        self.models_dir = models_dir
        self.device = "cpu-numpy"
        self._registry: dict[str, Any] = {}
        self._weights: dict[str, dict[str, np.ndarray]] = {}
        self.reload_registry()

    def reload_registry(self) -> None:
        if self.registry_path.exists():
            self._registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        else:
            self._registry = {"best_model": None, "models": {}}

    @property
    def registry(self) -> dict[str, Any]:
        return self._registry

    def list_models(self) -> list[dict[str, Any]]:
        items = []
        best = self._registry.get("best_model")
        for key, meta in self._registry.get("models", {}).items():
            entry = dict(meta)
            entry["id"] = key
            entry["is_best"] = key == best
            items.append(entry)
        return items

    def get_default_model_name(self) -> str:
        best = self._registry.get("best_model")
        if best and best in self._registry.get("models", {}):
            return str(best)
        models_map = self._registry.get("models", {})
        if models_map:
            return next(iter(models_map.keys()))
        raise RuntimeError("No trained models found in registry.")

    def _get_weights(self, model_name: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        models_map = self._registry.get("models", {})
        if model_name not in models_map:
            raise ValueError(f"Model {model_name!r} is not available. Choose from: {sorted(models_map.keys())}")
        meta = models_map[model_name]

        if model_name not in self._weights:
            lite_name = meta.get("lite_file", f"{model_name}_fp16.npz")
            lite_path = self.models_dir / lite_name
            if not lite_path.exists():
                raise FileNotFoundError(f"Lite weights missing: {lite_path}")
            with np.load(lite_path) as data:
                self._weights[model_name] = {k: data[k].astype(np.float32) for k in data.files}

        return self._weights[model_name], meta

    def predict(
        self,
        image: Image.Image,
        model_name: str | None = None,
        include_gradcam: bool = True,
        cam_alpha: float = 0.45,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        chosen = model_name or self.get_default_model_name()
        weights, meta = self._get_weights(chosen)

        rgb = image.convert("RGB")
        input_size = int(meta["input_size"])
        mean = np.asarray(meta["normalization_mean"], dtype=np.float32).reshape(3, 1, 1)
        std = np.asarray(meta["normalization_std"], dtype=np.float32).reshape(3, 1, 1)

        resized = rgb.resize((input_size, input_size), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        inp = (arr.transpose(2, 0, 1) - mean) / std  # (3, H, W)

        t0 = time.perf_counter()
        logits, feat = _FORWARDS[chosen](inp, weights)
        probs = _softmax(logits)
        pred_idx = int(probs.argmax())
        cam_idx = pred_idx if target_class is None else int(target_class)

        cam_payload = None
        if include_gradcam:
            heatmap = _compute_cam(feat, weights["fc_w"], cam_idx)
            heatmap_img, overlay_img = _render_cam_images(rgb, heatmap, alpha=cam_alpha, output_size=224)
            cam_payload = {
                "target_class": CIFAR10_CLASSES[cam_idx],
                "target_class_idx": cam_idx,
                "heatmap_data_url": _pil_to_base64_png(heatmap_img),
                "overlay_data_url": _pil_to_base64_png(overlay_img),
                "alpha": round(float(cam_alpha), 2),
            }
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_class = CIFAR10_CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
        ranked = [
            {
                "class_idx": int(i),
                "class_name": CIFAR10_CLASSES[int(i)],
                "emoji": CIFAR10_CLASS_EMOJIS[CIFAR10_CLASSES[int(i)]],
                "probability": round(float(probs[int(i)]), 6),
                "percent": round(float(probs[int(i)]) * 100.0, 2),
            }
            for i in probs.argsort()[::-1]
        ]

        spec = MODEL_SPECS.get(chosen, {})
        preview_img = rgb.resize((224, 224), Image.Resampling.BICUBIC)
        return {
            "model_id": chosen,
            "model_name": meta.get("display_name", spec.get("display_name", chosen)),
            "family": meta.get("family", spec.get("family", "")),
            "predicted_class": pred_class,
            "predicted_class_idx": pred_idx,
            "emoji": CIFAR10_CLASS_EMOJIS[pred_class],
            "confidence": round(confidence, 6),
            "confidence_percent": round(confidence * 100.0, 2),
            "latency_ms": round(latency_ms, 2),
            "probabilities": ranked,
            "input_preview_data_url": _pil_to_base64_png(preview_img),
            "gradcam": cam_payload,
            "image_size": list(rgb.size),
        }

    def predict_all(
        self,
        image: Image.Image,
        include_gradcam: bool = True,
        cam_alpha: float = 0.45,
    ) -> dict[str, Any]:
        results = [
            self.predict(
                image=image,
                model_name=model_name,
                include_gradcam=include_gradcam,
                cam_alpha=cam_alpha,
            )
            for model_name in self._registry.get("models", {}).keys()
        ]
        return {
            "best_model": self._registry.get("best_model"),
            "results": results,
        }
