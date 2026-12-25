
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import gc
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras

BASE_DIR = Path(__file__).resolve().parent

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

MODELS = [
    ("Digit", "digit_model.keras", "digit_labels.json", 10, 28),
    ("English", "english_model.keras", "english_labels.json", 52, 28),
    ("Arabic", "arabic_model.keras", "arabic_labels.json", 28, 32),
    ("Urdu", "urdu_model.keras", "urdu_labels.json", 40, 32),
]

print("=" * 60)
print("SCRIPTVISION AI - LOCAL MODEL VERIFICATION")
print("=" * 60)

print(f"TensorFlow Version: {tf.__version__}")
print(f"Keras Version: {keras.__version__}")
print(f"CPU Devices: {len(tf.config.list_physical_devices('CPU'))}")
print(f"Project Directory: {BASE_DIR}")

results = []

for name, model_file, labels_file, classes, size in MODELS:
    model = None

    print("\n" + "-" * 60)
    print(f"Testing {name} Recognition Model")
    print("-" * 60)

    try:
        model_paths = [
            path
            for path in BASE_DIR.glob("*/models/" + model_file)
            if path.is_file()
        ]

        if len(model_paths) != 1:
            raise RuntimeError(
                f"Expected one {model_file}, found {len(model_paths)}"
            )

        model_path = model_paths[0]
        labels_path = model_path.parent / labels_file

        if not labels_path.exists():
            raise FileNotFoundError(labels_path)

        with open(labels_path, "r", encoding="utf-8") as file:
            labels = json.load(file)

        if len(labels) != classes:
            raise ValueError("Incorrect number of labels")

        print("Model file: FOUND")
        print("Labels file: FOUND")

        start = time.perf_counter()

        model = keras.models.load_model(
            model_path,
            compile=False
        )

        loading_time = time.perf_counter() - start

        print("Model loading: SUCCESS")
        print(f"Input shape: {model.input_shape}")
        print(f"Output shape: {model.output_shape}")
        print(f"Total parameters: {model.count_params():,}")
        print(f"Number of labels: {len(labels)}")
        print(f"Loading time: {loading_time:.2f} seconds")

        assert tuple(model.input_shape[1:]) == (size, size, 1)
        assert model.output_shape[-1] == classes

        sample = np.random.default_rng(42).random(
            (1, size, size, 1)
        ).astype(np.float32)

        model(sample, training=False)

        start = time.perf_counter()

        prediction = model(
            sample,
            training=False
        ).numpy()

        inference_time = time.perf_counter() - start

        assert prediction.shape == (1, classes)
        assert np.all(np.isfinite(prediction))
        assert np.all(prediction >= 0)
        assert np.allclose(prediction.sum(axis=1), 1.0, atol=1e-4)

        print("Forward pass: SUCCESS")
        print("Probability verification: PASSED")
        print(f"Inference time: {inference_time * 1000:.2f} ms")
        print("Final status: PASSED")

        results.append((name, "PASSED"))

    except Exception as error:
        print(f"ERROR: {error}")
        results.append((name, "FAILED"))

    finally:
        del model
        keras.backend.clear_session()
        gc.collect()

print("\n" + "=" * 60)
print("FINAL VERIFICATION SUMMARY")
print("=" * 60)

for name, status in results:
    print(f"{name:<15}: {status}")

passed = sum(status == "PASSED" for _, status in results)

print(f"\nModels verified: {passed}/{len(MODELS)}")

if passed == len(MODELS):
    print("ALL FOUR MODELS ARE WORKING SUCCESSFULLY!")
    print("Ready for Flask application integration.")
else:
    print("Some models require troubleshooting.")

print("=" * 60)
