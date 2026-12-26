"""Shared configuration and constants for the CIFAR-10 Image Classifier project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
SAMPLES_DIR = BASE_DIR / "static" / "samples"

REGISTRY_PATH = MODELS_DIR / "registry.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
EDA_REPORT_PATH = REPORTS_DIR / "eda_report.json"

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR10_CLASS_EMOJIS = {
    "airplane": "✈️",
    "automobile": "🚗",
    "bird": "🐦",
    "cat": "🐱",
    "deer": "🦌",
    "dog": "🐶",
    "frog": "🐸",
    "horse": "🐴",
    "ship": "🚢",
    "truck": "🚚",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42
NUM_CLASSES = len(CIFAR10_CLASSES)
VAL_SIZE = 5000  # 10% stratified validation split from official 50,000 train images

MODEL_SPECS = {
    "custom_cnn": {
        "display_name": "Custom CIFAR CNN",
        "short_name": "Custom CNN",
        "architecture": "3-stage Residual-style ConvNet (from scratch)",
        "family": "From Scratch",
        "input_size": 32,
        "normalization": "train_split",
    },
    "resnet18": {
        "display_name": "ResNet18 (Transfer)",
        "short_name": "ResNet18",
        "architecture": "ImageNet-pretrained ResNet18 (partial fine-tuning)",
        "family": "Transfer Learning",
        "input_size": 64,
        "normalization": "imagenet",
    },
    "mobilenet_v2": {
        "display_name": "MobileNetV2 (Transfer)",
        "short_name": "MobileNetV2",
        "architecture": "ImageNet-pretrained MobileNetV2 (partial fine-tuning)",
        "family": "Transfer Learning",
        "input_size": 64,
        "normalization": "imagenet",
    },
}


def ensure_dirs() -> None:
    """Create required project directories if missing."""
    for path in (DATA_DIR, RAW_DATA_DIR, MODELS_DIR, REPORTS_DIR, SAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)
