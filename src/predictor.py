"""Inference and Grad-CAM prediction service used by the Flask app and CLI."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .config import CIFAR10_CLASSES, CIFAR10_CLASS_EMOJIS, MODEL_SPECS, MODELS_DIR, REGISTRY_PATH
from .gradcam import GradCAM, render_gradcam_images
from .models import build_model, get_gradcam_target_layer


def _pil_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class ImageClassifierService:
    """Thread-safe lazy loader and predictor for trained CIFAR-10 models."""

    def __init__(self, registry_path: Path = REGISTRY_PATH, models_dir: Path = MODELS_DIR) -> None:
        self.registry_path = registry_path
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._registry: dict[str, Any] = {}
        self._loaded_models: dict[str, torch.nn.Module] = {}
        self._transforms: dict[str, transforms.Compose] = {}
        self.reload_registry()

    def reload_registry(self) -> None:
        """Load model registry JSON from disk."""
        if self.registry_path.exists():
            self._registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        else:
            self._registry = {"best_model": None, "models": {}}

    @property
    def registry(self) -> dict[str, Any]:
        return self._registry

    def list_models(self) -> list[dict[str, Any]]:
        """Return metadata for all registered models."""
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
        raise RuntimeError("No trained models found in registry. Run `python -m src.train` first.")

    def _get_model_and_transform(self, model_name: str) -> tuple[torch.nn.Module, transforms.Compose, dict[str, Any]]:
        models_map = self._registry.get("models", {})
        if model_name not in models_map:
            raise ValueError(f"Model {model_name!r} is not available. Choose from: {sorted(models_map.keys())}")
        meta = models_map[model_name]

        if model_name not in self._loaded_models:
            ckpt_path = self.models_dir / meta["checkpoint_file"]
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")

            model = build_model(model_name, num_classes=len(CIFAR10_CLASSES), pretrained=False)
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self._loaded_models[model_name] = model

            input_size = int(meta["input_size"])
            mean = tuple(meta["normalization_mean"])
            std = tuple(meta["normalization_std"])
            self._transforms[model_name] = transforms.Compose(
                [
                    transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )

        return self._loaded_models[model_name], self._transforms[model_name], meta

    def predict(
        self,
        image: Image.Image,
        model_name: str | None = None,
        include_gradcam: bool = True,
        cam_alpha: float = 0.45,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Predict class probabilities and optional Grad-CAM overlay for a PIL Image."""
        chosen = model_name or self.get_default_model_name()
        model, tf, meta = self._get_model_and_transform(chosen)

        rgb = image.convert("RGB")
        inp = tf(rgb).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        if include_gradcam:
            gradcam = GradCAM(model, get_gradcam_target_layer(model, chosen))
            heatmap, cam_class_idx, logits = gradcam.generate(inp, class_idx=target_class)
            heatmap_img, overlay_img = render_gradcam_images(rgb, heatmap, alpha=cam_alpha, output_size=224)
            cam_payload = {
                "target_class": CIFAR10_CLASSES[cam_class_idx],
                "target_class_idx": cam_class_idx,
                "heatmap_data_url": _pil_to_base64_png(heatmap_img),
                "overlay_data_url": _pil_to_base64_png(overlay_img),
                "alpha": round(float(cam_alpha), 2),
            }
        else:
            with torch.no_grad():
                logits = model(inp)
            cam_payload = None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        pred_idx = int(probs.argmax())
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
        """Run inference across all registered models for side-by-side comparison."""
        results = []
        for model_name in self._registry.get("models", {}).keys():
            results.append(
                self.predict(
                    image=image,
                    model_name=model_name,
                    include_gradcam=include_gradcam,
                    cam_alpha=cam_alpha,
                )
            )
        return {
            "best_model": self._registry.get("best_model"),
            "results": results,
        }
