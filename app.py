"""Flask web application for the CIFAR-10 Image Classifier & Grad-CAM Studio."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from src.config import (
    CIFAR10_CLASSES,
    CIFAR10_CLASS_EMOJIS,
    EDA_REPORT_PATH,
    METRICS_PATH,
    REPORTS_DIR,
    SAMPLES_DIR,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}


def _create_service():
    """Use full PyTorch backend locally when installed; auto-fallback to pure NumPy on Vercel."""
    backend = os.environ.get("INFERENCE_BACKEND", "auto").lower()
    if backend == "lite":
        from src.lite_predictor import LiteImageClassifierService

        return LiteImageClassifierService()
    if backend == "torch":
        from src.predictor import ImageClassifierService

        return ImageClassifierService()
    try:
        from src.predictor import ImageClassifierService

        return ImageClassifierService()
    except ImportError:
        from src.lite_predictor import LiteImageClassifierService

        return LiteImageClassifierService()


service = _create_service()


def _load_json_if_exists(path: Path) -> dict | list | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _parse_alpha(raw: str | None, default: float = 0.45) -> float:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return max(0.05, min(0.95, val))


def _load_image_from_request() -> tuple[Image.Image | None, dict | None, tuple[str, int] | None]:
    """Extract an uploaded image or bundled CIFAR-10 sample image from the request."""
    sample_id = request.form.get("sample_id") or (
        request.get_json(silent=True) or {}
    ).get("sample_id")

    if sample_id:
        manifest = _load_json_if_exists(SAMPLES_DIR / "manifest.json") or []
        match = next((item for item in manifest if item["id"] == sample_id), None)
        if not match:
            return None, None, (f"Sample image {sample_id!r} not found.", 404)
        sample_path = SAMPLES_DIR / match["filename"]
        if not sample_path.exists():
            return None, None, (f"Sample file missing: {match['filename']}", 404)
        return Image.open(sample_path).convert("RGB"), match, None

    if "image" not in request.files:
        return None, None, ("Please upload an image file or select a sample image.", 400)

    file = request.files["image"]
    if not file or not file.filename:
        return None, None, ("No image file selected.", 400)
    if not _allowed_file(file.filename):
        return (
            None,
            None,
            (f"Unsupported file format. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}", 400),
        )

    try:
        data = file.read()
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return img, None, None
    except (UnidentifiedImageError, OSError):
        return None, None, ("The uploaded file could not be decoded as a valid image.", 400)


@app.route("/")
def index():
    return render_template("index.html", classes=CIFAR10_CLASSES, emojis=CIFAR10_CLASS_EMOJIS)


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "models_loaded": len(service.registry.get("models", {})),
            "best_model": service.registry.get("best_model"),
            "device": str(service.device),
        }
    )


@app.route("/api/models")
def api_models():
    service.reload_registry()
    return jsonify(
        {
            "best_model": service.registry.get("best_model"),
            "split_info": service.registry.get("split_info"),
            "classes": CIFAR10_CLASSES,
            "emojis": CIFAR10_CLASS_EMOJIS,
            "models": service.list_models(),
        }
    )


@app.route("/api/samples")
def api_samples():
    manifest = _load_json_if_exists(SAMPLES_DIR / "manifest.json") or []
    return jsonify({"samples": manifest, "emojis": CIFAR10_CLASS_EMOJIS})


@app.route("/api/metrics")
def api_metrics():
    metrics = _load_json_if_exists(METRICS_PATH)
    if metrics is None:
        return jsonify({"error": "Metrics report not found. Run `python -m src.train` first."}), 404
    return jsonify(metrics)


@app.route("/api/eda")
def api_eda():
    eda = _load_json_if_exists(EDA_REPORT_PATH)
    if eda is None:
        return jsonify({"error": "EDA report not found. Run `python -m src.train` first."}), 404
    return jsonify(eda)


@app.route("/reports/<path:filename>")
def serve_report_asset(filename: str):
    return send_from_directory(REPORTS_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    img, sample_meta, err = _load_image_from_request()
    if err is not None:
        msg, code = err
        return jsonify({"error": msg}), code

    json_body = request.get_json(silent=True) or {}
    model_id = request.form.get("model") or json_body.get("model") or None
    compare_all_raw = request.form.get("compare_all") or str(json_body.get("compare_all", "false"))
    compare_all = str(compare_all_raw).lower() in {"1", "true", "yes", "on"}
    cam_raw = request.form.get("gradcam") or str(json_body.get("gradcam", "true"))
    include_gradcam = str(cam_raw).lower() not in {"0", "false", "no", "off"}
    alpha = _parse_alpha(request.form.get("alpha") or str(json_body.get("alpha", "0.45")))

    target_class_raw = request.form.get("target_class") or json_body.get("target_class")
    target_class = None
    if target_class_raw not in (None, "", "auto"):
        try:
            target_class = int(target_class_raw)
        except ValueError:
            if str(target_class_raw) in CIFAR10_CLASSES:
                target_class = CIFAR10_CLASSES.index(str(target_class_raw))

    try:
        if compare_all:
            payload = service.predict_all(img, include_gradcam=include_gradcam, cam_alpha=alpha)
            payload["mode"] = "compare"
            payload["sample"] = sample_meta
            return jsonify(payload)

        result = service.predict(
            img,
            model_name=model_id,
            include_gradcam=include_gradcam,
            cam_alpha=alpha,
            target_class=target_class,
        )
        result["mode"] = "single"
        result["sample"] = sample_meta
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Image is too large. Maximum allowed upload size is 8 MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
