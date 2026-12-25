
import json
import base64

from pathlib import Path

import cv2
import numpy as np

from services.recognition import (
    recognize_image,
    recognize_canvas_image,
    recognize_uploaded_image
)

from services.preprocessing import (
    image_to_base64
)

from services.model_manager import (
    model_manager
)

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    BASE_DIR
    / "static"
    / "images"
    / "recognition_tests"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def create_test_image(text):

    font = cv2.FONT_HERSHEY_SIMPLEX

    scale = 2.5
    thickness = 5

    width = 60

    for character in text:

        if character == " ":
            width += 85

        else:

            size, _ = cv2.getTextSize(
                character,
                font,
                scale,
                thickness
            )

            width += size[0] + 20

    image = np.full(
        (160, width),
        255,
        dtype=np.uint8
    )

    x = 30

    for character in text:

        if character == " ":

            x += 85
            continue

        cv2.putText(
            image,
            character,
            (x, 115),
            font,
            scale,
            0,
            thickness,
            cv2.LINE_AA
        )

        size, _ = cv2.getTextSize(
            character,
            font,
            scale,
            thickness
        )

        x += size[0] + 20

    return image


def create_script_test_image():

    image = np.full(
        (220, 220),
        255,
        dtype=np.uint8
    )

    points = np.array([
        [45, 90],
        [55, 130],
        [85, 145],
        [145, 145],
        [175, 125],
        [180, 90]
    ], dtype=np.int32)

    cv2.polylines(
        image,
        [points],
        False,
        0,
        10,
        cv2.LINE_AA
    )

    cv2.circle(
        image,
        (112, 175),
        8,
        0,
        -1
    )

    return image


def save_base64_image(data, path):

    encoded = data.split(
        ",",
        1
    )[1]

    path.write_bytes(
        base64.b64decode(encoded)
    )


tests = [
    ("7", "single_digit", "auto", 1),
    ("299", "multiple_digits", "auto", 3),
    ("1234567890", "multiple_digits", "auto", 10),
    ("001234", "multiple_digits", "auto", 6),
    ("A", "english_character", "uppercase", 1),
    ("b", "english_character", "lowercase", 1),
    ("HELLO", "english_word", "uppercase", 5),
    ("HELLO WORLD", "english_sentence", "uppercase", 10),
    ("hello world", "english_sentence", "lowercase", 10),
    ("Arabic sample", "arabic_character", "auto", 1),
    ("Urdu sample", "urdu_character", "auto", 1)
]

print("=" * 65)
print("SCRIPTVISION AI - RECOGNITION ENGINE TEST")
print("=" * 65)

results = []

passed = 0

exact_matches = 0

text_tests = 0

for index, test in enumerate(
    tests,
    start=1
):

    text, mode, case_mode, expected_count = test

    print("\n" + "-" * 65)
    print(f"Test {index}: {text}")
    print(f"Mode: {mode}")

    try:

        if mode in (
            "arabic_character",
            "urdu_character"
        ):

            image = create_script_test_image()

        else:

            image = create_test_image(text)

        result = recognize_image(
            image,
            mode,
            case_mode
        )

        assert result["success"]

        assert result[
            "character_count"
        ] == expected_count

        assert 0 <= result[
            "average_confidence"
        ] <= 100

        assert len(
            result["predictions"]
        ) == expected_count

        for prediction in result["predictions"]:

            assert len(
                prediction["top_predictions"]
            ) == 3

        print(
            f"Prediction: "
            f"{result['recognized_text']}"
        )

        print(
            f"Characters: "
            f"{result['character_count']}"
        )

        print(
            f"Average confidence: "
            f"{result['average_confidence']:.2f}%"
        )

        print(
            f"Processing time: "
            f"{result['processing_time_ms']:.2f} ms"
        )

        if mode not in (
            "arabic_character",
            "urdu_character"
        ):

            text_tests += 1

            exact = (
                result["recognized_text"] == text
            )

            if exact:
                exact_matches += 1

            print(
                f"Exact text match: "
                f"{'YES' if exact else 'NO'}"
            )

        else:

            exact = None

            print(
                "Character mapping accuracy: "
                "Not evaluated"
            )

        save_base64_image(
            result["original_image"],
            OUTPUT_DIR
            / f"test_{index:02d}_original.png"
        )

        save_base64_image(
            result["annotated_image"],
            OUTPUT_DIR
            / f"test_{index:02d}_recognized.png"
        )

        results.append({
            "test": text,
            "mode": mode,
            "prediction": result[
                "recognized_text"
            ],
            "confidence": result[
                "average_confidence"
            ],
            "character_count": result[
                "character_count"
            ],
            "processing_time_ms": result[
                "processing_time_ms"
            ],
            "exact_match": exact,
            "status": "PASSED"
        })

        print("Recognition pipeline: PASSED")

        passed += 1

    except Exception as error:

        print(f"ERROR: {error}")

        results.append({
            "test": text,
            "mode": mode,
            "status": "FAILED",
            "error": str(error)
        })

        print("Recognition pipeline: FAILED")

print("\n" + "=" * 65)
print("CANVAS AND IMAGE UPLOAD TEST")
print("=" * 65)

image = create_test_image("7")

encoded = image_to_base64(image)

canvas_result = recognize_canvas_image(
    encoded,
    "single_digit"
)

assert canvas_result["success"]

print("Canvas recognition: PASSED")

success, buffer = cv2.imencode(
    ".png",
    image
)

assert success

upload_result = recognize_uploaded_image(
    buffer.tobytes(),
    "single_digit"
)

assert upload_result["success"]

assert (
    canvas_result["recognized_text"]
    == upload_result["recognized_text"]
)

print("Image upload recognition: PASSED")

print("\n" + "=" * 65)
print("BLANK IMAGE REJECTION")
print("=" * 65)

blank = np.full(
    (160, 300),
    255,
    dtype=np.uint8
)

try:

    recognize_image(
        blank,
        "single_digit"
    )

except ValueError:

    print("Blank image rejection: PASSED")

else:

    raise AssertionError(
        "Blank image rejection failed"
    )

model_manager.release_model()

summary = {
    "total_pipeline_tests": len(tests),
    "passed": passed,
    "failed": len(tests) - passed,
    "completed_text_tests": text_tests,
    "exact_text_matches": exact_matches,
    "canvas_test": "PASSED",
    "upload_test": "PASSED",
    "blank_image_test": "PASSED",
    "results": results
}

with open(
    OUTPUT_DIR / "recognition_test_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 65)
print("FINAL RECOGNITION SUMMARY")
print("=" * 65)

print(f"Total pipeline tests: {len(tests)}")
print(f"Passed: {passed}")
print(f"Failed: {len(tests) - passed}")

print(
    f"Exact text matches: "
    f"{exact_matches}/{text_tests}"
)

print("Canvas recognition: PASSED")
print("Image upload recognition: PASSED")
print("Blank image rejection: PASSED")

if passed == len(tests):

    print(
        "ALL RECOGNITION PIPELINE TESTS PASSED!"
    )

    print(
        "Ready for Flask backend integration."
    )

else:

    print(
        "Some recognition tests require troubleshooting."
    )

print(f"Results saved in: {OUTPUT_DIR}")
print("=" * 65)
