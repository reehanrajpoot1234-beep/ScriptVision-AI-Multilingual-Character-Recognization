
from pathlib import Path

import cv2
import numpy as np

from services.preprocessing import (
    preprocess_character,
    image_to_base64,
    decode_base64_image
)

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    BASE_DIR
    / "static"
    / "images"
    / "preprocessing_tests"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 60)
print("SCRIPTVISION AI - PREPROCESSING TEST")
print("=" * 60)

image = np.full(
    (220, 220),
    255,
    dtype=np.uint8
)

cv2.putText(
    image,
    "7",
    (55, 165),
    cv2.FONT_HERSHEY_SIMPLEX,
    5,
    0,
    10,
    cv2.LINE_AA
)

cv2.imwrite(
    str(OUTPUT_DIR / "original.png"),
    image
)

languages = {
    "digit": 28,
    "english": 28,
    "arabic": 32,
    "urdu": 32
}

for language, size in languages.items():

    result = preprocess_character(
        image,
        language
    )

    model_input = result["model_input"]

    assert model_input.shape == (
        1, size, size, 1
    )

    assert model_input.dtype == np.float32

    assert np.all(
        np.isfinite(model_input)
    )

    assert model_input.min() >= 0

    assert model_input.max() <= 1

    preview = cv2.resize(
        result["processed_image"],
        (224, 224),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / f"{language}_processed.png"
        ),
        preview
    )

    print(f"\n{language.upper()} MODEL")
    print(f"Input shape: {model_input.shape}")
    print(f"Data type: {model_input.dtype}")
    print(f"Minimum value: {model_input.min():.2f}")
    print(f"Maximum value: {model_input.max():.2f}")
    print("Preprocessing: PASSED")

print("\n" + "-" * 60)
print("BLANK IMAGE REJECTION TEST")
print("-" * 60)

blank_images = [
    np.full((100, 100), 255, dtype=np.uint8),
    np.zeros((100, 100), dtype=np.uint8),
    np.zeros((100, 100, 4), dtype=np.uint8)
]

for index, blank in enumerate(
    blank_images,
    start=1
):

    try:
        preprocess_character(
            blank,
            "digit"
        )

    except ValueError:
        print(f"Blank image {index}: REJECTED")

    else:
        raise AssertionError(
            "Blank image rejection failed"
        )

print("\n" + "-" * 60)
print("BACKGROUND INVERSION TEST")
print("-" * 60)

inverted = cv2.bitwise_not(image)

normal_result = preprocess_character(
    image,
    "digit"
)

inverted_result = preprocess_character(
    inverted,
    "digit"
)

assert np.allclose(
    normal_result["model_input"],
    inverted_result["model_input"]
)

print("White background: PASSED")
print("Black background: PASSED")

print("\n" + "-" * 60)
print("BASE64 IMAGE TEST")
print("-" * 60)

encoded = image_to_base64(image)

decoded = decode_base64_image(encoded)

assert decoded.shape == (
    220, 220, 3
)

print("Image encoding: PASSED")
print("Image decoding: PASSED")

print("\n" + "-" * 60)
print("DISCONNECTED DOT PRESERVATION TEST")
print("-" * 60)

dot_image = np.full(
    (220, 220),
    255,
    dtype=np.uint8
)

cv2.rectangle(
    dot_image,
    (45, 80),
    (175, 110),
    0,
    -1
)

cv2.circle(
    dot_image,
    (110, 155),
    9,
    0,
    -1
)

for language in ("arabic", "urdu"):

    result = preprocess_character(
        dot_image,
        language
    )

    processed = result["processed_image"]

    _, mask = cv2.threshold(
        processed,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    components, _ = cv2.connectedComponents(
        mask
    )

    assert components - 1 == 2

    preview = cv2.resize(
        processed,
        (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / f"{language}_dot_test.png"
        ),
        preview
    )

    print(f"{language.upper()} dot preservation: PASSED")

print("\n" + "=" * 60)
print("ALL PREPROCESSING TESTS PASSED!")
print(f"Test images saved in: {OUTPUT_DIR}")
print("=" * 60)
