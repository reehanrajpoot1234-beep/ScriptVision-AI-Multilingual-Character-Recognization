
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

APP_NAME = "ScriptVision AI"
APP_VERSION = "1.0.0"

HOST = "127.0.0.1"
PORT = 5000
DEBUG = False

MAX_CONTENT_LENGTH = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "bmp",
    "webp"
}

STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
TEMPLATE_DIR = BASE_DIR / "templates"

try:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

CPU_THREADS = 4
INTER_OP_THREADS = 2

MAX_IMAGE_DIMENSION = 2048
MAX_CHARACTERS = 100
TOP_K = 3

MODEL_CONFIG = {
    "digit": {
        "name": "Digit Recognition",
        "language": "Digits",
        "model_file": "digit_model.keras",
        "labels_file": "digit_labels.json",
        "input_size": 28,
        "classes": 10,
        "dataset": "MNIST",
        "direction": "ltr",
        "supports_multiple": True
    },
    "english": {
        "name": "English Recognition",
        "language": "English",
        "model_file": "english_model.keras",
        "labels_file": "english_labels.json",
        "input_size": 28,
        "classes": 52,
        "dataset": "EMNIST ByClass",
        "direction": "ltr",
        "supports_multiple": True
    },
    "arabic": {
        "name": "Arabic Recognition",
        "language": "Arabic",
        "model_file": "arabic_model.keras",
        "labels_file": "arabic_labels.json",
        "input_size": 32,
        "classes": 28,
        "dataset": "AHCD",
        "direction": "rtl",
        "supports_multiple": False
    },
    "urdu": {
        "name": "Urdu Recognition",
        "language": "Urdu",
        "model_file": "urdu_model.keras",
        "labels_file": "urdu_labels.json",
        "input_size": 32,
        "classes": 40,
        "dataset": "UHaT",
        "direction": "rtl",
        "supports_multiple": False
    }
}


def get_model_config(language):
    language = language.lower().strip()

    if language not in MODEL_CONFIG:
        raise ValueError(
            f"Unsupported language: {language}"
        )

    return MODEL_CONFIG[language]


def get_model_path(language):
    config = get_model_config(language)

    paths = [
        path
        for path in BASE_DIR.glob(
            "*/models/" + config["model_file"]
        )
        if path.is_file()
    ]

    if len(paths) != 1:
        raise FileNotFoundError(
            f"Expected one model for {language}, "
            f"found {len(paths)}"
        )

    return paths[0]


def get_labels_path(language):
    config = get_model_config(language)

    path = (
        get_model_path(language).parent
        / config["labels_file"]
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def get_results_path(language):
    return get_model_path(language).parent.parent / "results"


def get_graphs_path(language):
    return get_model_path(language).parent.parent / "graphs"
