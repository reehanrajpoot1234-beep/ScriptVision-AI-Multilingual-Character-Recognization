
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import gc
import json
import time
import threading

import numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

from config import (
    MODEL_CONFIG,
    CPU_THREADS,
    INTER_OP_THREADS,
    TOP_K,
    get_model_config,
    get_model_path,
    get_labels_path
)

class TFLiteModel:

    def __init__(self, path):
        self.net = Interpreter(model_path=str(path), num_threads=CPU_THREADS)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]
        self.output = self.net.get_output_details()[0]
        self.input_shape = tuple(self.input["shape"])
        self.output_shape = tuple(self.output["shape"])

    def __call__(self, image, training=False):
        self.net.set_tensor(self.input["index"], image)
        self.net.invoke()
        return self.net.get_tensor(self.output["index"])


class ModelManager:

    def __init__(self):
        self.model = None
        self.labels = None
        self.active_language = None
        self.loading_time = 0.0
        self.lock = threading.RLock()

    def load_labels(self, language):
        path = get_labels_path(language)

        with open(path, "r", encoding="utf-8") as file:
            labels = json.load(file)

        if isinstance(labels, list):
            labels = {
                str(index): str(label)
                for index, label in enumerate(labels)
            }

        if not isinstance(labels, dict):
            raise ValueError("Invalid label file format")

        labels = {
            str(key): str(value)
            for key, value in labels.items()
        }

        expected = get_model_config(language)["classes"]

        expected_keys = {
            str(index)
            for index in range(expected)
        }

        if set(labels.keys()) != expected_keys:
            raise ValueError(
                f"Invalid label mapping for {language}"
            )

        return labels

    def load_model(self, language):
        language = language.lower().strip()

        with self.lock:

            config = get_model_config(language)

            if (
                self.active_language == language
                and self.model is not None
            ):
                return self.model

            self.release_model()

            model_path = get_model_path(language)
            labels = self.load_labels(language)

            start = time.perf_counter()

            model = TFLiteModel(model_path.with_suffix(".tflite"))

            size = config["input_size"]

            if tuple(model.input_shape[1:]) != (
                size,
                size,
                1
            ):
                raise ValueError("Invalid model input shape")

            if model.output_shape[-1] != config["classes"]:
                raise ValueError("Invalid model output shape")

            self.model = model
            self.labels = labels
            self.active_language = language

            self.loading_time = (
                time.perf_counter() - start
            )

            print(
                f"[MODEL] {config['name']} loaded "
                f"in {self.loading_time:.2f} seconds"
            )

            return self.model

    def release_model(self):

        with self.lock:

            if self.model is not None:
                self.model = None
                self.labels = None
                self.active_language = None
                self.loading_time = 0.0

                gc.collect()

    def prepare_input(self, image, language):

        config = get_model_config(language)
        size = config["input_size"]

        image = np.asarray(
            image,
            dtype=np.float32
        )

        if image.shape == (size, size):
            image = image.reshape(
                1, size, size, 1
            )

        elif image.shape == (size, size, 1):
            image = image.reshape(
                1, size, size, 1
            )

        if image.shape != (1, size, size, 1):
            raise ValueError(
                f"Expected input shape "
                f"(1, {size}, {size}, 1)"
            )

        if not np.all(np.isfinite(image)):
            raise ValueError(
                "Image contains invalid values"
            )

        if image.min() < 0 or image.max() > 1:
            raise ValueError(
                "Image must be normalized between 0 and 1"
            )

        if np.ptp(image) < 0.01:
            raise ValueError(
                "Blank image detected"
            )

        return image

    def predict(
        self,
        image,
        language,
        case_mode="auto"
    ):

        language = language.lower().strip()

        if case_mode not in (
            "auto",
            "uppercase",
            "lowercase"
        ):
            raise ValueError("Invalid case mode")

        if language != "english" and case_mode != "auto":
            raise ValueError(
                "Case mode is only supported for English"
            )

        with self.lock:

            image = self.prepare_input(
                image,
                language
            )

            model = self.load_model(language)

            start = time.perf_counter()

            probabilities = model(
                image,
                training=False
            )[0]

            inference_time = (
                time.perf_counter() - start
            ) * 1000

            if not np.all(np.isfinite(probabilities)):
                raise ValueError(
                    "Invalid prediction probabilities"
                )

            if (
                np.any(probabilities < 0)
                or not np.isclose(
                    probabilities.sum(),
                    1.0,
                    atol=1e-4
                )
            ):
                raise ValueError(
                    "Invalid probability distribution"
                )

            raw_index = int(
                np.argmax(probabilities)
            )

            raw_character = self.labels[
                str(raw_index)
            ]

            raw_confidence = float(
                probabilities[raw_index] * 100
            )

            candidates = []

            if (
                language == "english"
                and case_mode != "auto"
            ):

                grouped = {}

                for index, probability in enumerate(
                    probabilities
                ):
                    character = self.labels[str(index)]

                    if case_mode == "uppercase":
                        character = character.upper()
                    else:
                        character = character.lower()

                    grouped[character] = (
                        grouped.get(character, 0.0)
                        + float(probability)
                    )

                for character, probability in grouped.items():
                    candidates.append({
                        "character": character,
                        "confidence": round(
                            probability * 100,
                            2
                        )
                    })

            else:

                for index, probability in enumerate(
                    probabilities
                ):
                    candidates.append({
                        "class_id": index,
                        "character": self.labels[str(index)],
                        "confidence": round(
                            float(probability) * 100,
                            2
                        )
                    })

            candidates.sort(
                key=lambda item: item["confidence"],
                reverse=True
            )

            top_predictions = candidates[:TOP_K]

            best = top_predictions[0]

            return {
                "success": True,
                "language": language,
                "character": best["character"],
                "confidence": best["confidence"],
                "raw_character": raw_character,
                "raw_confidence": round(
                    raw_confidence,
                    2
                ),
                "top_predictions": top_predictions,
                "case_mode": case_mode,
                "inference_time_ms": round(
                    inference_time,
                    2
                )
            }

    def get_status(self):

        with self.lock:

            available_models = {}

            for language, config in MODEL_CONFIG.items():

                try:
                    get_model_path(language)
                    get_labels_path(language)

                    available = True

                except (FileNotFoundError, ValueError):
                    available = False

                available_models[language] = {
                    "name": config["name"],
                    "dataset": config["dataset"],
                    "classes": config["classes"],
                    "available": available,
                    "loaded": (
                        self.active_language == language
                        and self.model is not None
                    )
                }

            return {
                "active_model": self.active_language,
                "loading_time": round(
                    self.loading_time,
                    2
                ),
                "device": "CPU",
                "models": available_models
            }


model_manager = ModelManager()
