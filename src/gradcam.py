"""Pure PyTorch Grad-CAM implementation and visualization overlays."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    """Compute class-discriminative Grad-CAM localization heatmaps."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self._activations = output.detach()
            if output.requires_grad:
                output.register_hook(self._save_gradient)

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def _clear_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """Generate a normalized [0, 1] Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor:
            Single image tensor of shape (1, C, H, W).
        class_idx:
            Target class index; defaults to the argmax prediction.

        Returns
        -------
        heatmap:
            2D float32 numpy array in [0, 1] resized to (H, W) of the input tensor.
        target_class:
            The class index used for attribution.
        logits:
            Detached raw logits tensor of shape (1, num_classes).
        """
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected input tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}")

        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None
        self._register_hooks()

        try:
            # Ensure gradients flow even if earlier backbone layers are frozen.
            inp = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(inp)
            if class_idx is None:
                target_class = int(logits.argmax(dim=1).item())
            else:
                target_class = int(class_idx)

            score = logits[0, target_class]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=(input_tensor.shape[2], input_tensor.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
            c_min, c_max = float(cam_np.min()), float(cam_np.max())
            if c_max - c_min > 1e-8:
                cam_np = (cam_np - c_min) / (c_max - c_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)
            return cam_np, target_class, logits.detach()
        finally:
            self._clear_hooks()
            self.model.train(was_training)


def render_gradcam_images(
    original_rgb: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    output_size: int = 224,
    colormap_name: str = "turbo",
) -> tuple[Image.Image, Image.Image]:
    """Render pure Grad-CAM heatmap and blended overlay images.

    Returns
    -------
    (heatmap_img, overlay_img) as RGB PIL Images sized (output_size, output_size).
    """
    base = original_rgb.convert("RGB").resize((output_size, output_size), Image.Resampling.BICUBIC)
    cam_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    cam_resized = Image.fromarray(cam_uint8, mode="L").resize(
        (output_size, output_size),
        Image.Resampling.BICUBIC,
    )
    cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0

    cmap = colormaps.get_cmap(colormap_name)
    heat_rgb = (cmap(cam_norm)[..., :3] * 255.0).clip(0, 255).astype(np.uint8)
    heatmap_img = Image.fromarray(heat_rgb, mode="RGB")

    base_arr = np.asarray(base, dtype=np.float32)
    heat_arr = heat_rgb.astype(np.float32)
    blended = ((1.0 - alpha) * base_arr + alpha * heat_arr).clip(0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(blended, mode="RGB")
    return heatmap_img, overlay_img
