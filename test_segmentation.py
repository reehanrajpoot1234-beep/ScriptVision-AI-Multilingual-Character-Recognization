
from pathlib import Path

import cv2
import numpy as np

from services.segmentation import segment_image

from services.preprocessing import (
    preprocess_character
)

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    BASE_DIR
    / "static"
    / "images"
    / "segmentation_tests"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def create_test_image(text):

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = 2.0
    thickness = 4

    character_gap = 14
    word_gap = 65
    padding = 25

    width = padding * 2

    for character in text:

        if character == " ":
            width += word_gap

        else:

            size, _ = cv2.getTextSize(
                character,
                font,
                font_scale,
                thickness
            )

            width += size[0] + character_gap

    image = np.full(
        (130, width),
        255,
        dtype=np.uint8
    )

    x = padding

    for character in text:

        if character == " ":

            x += word_gap
            continue

        cv2.putText(
            image,
            character,
            (x, 90),
            font,
            font_scale,
            0,
            thickness,
            cv2.LINE_AA
        )

        size, _ = cv2.getTextSize(
            character,
            font,
            font_scale,
            thickness
        )

        x += size[0] + character_gap

    return image


tests = [
    ("299", "multiple_digits", 3, 0),
    ("1234567890", "multiple_digits", 10, 0),
    ("001234", "multiple_digits", 6, 0),
    ("454528462599", "multiple_digits", 12, 0),
    ("HELLO", "english_word", 5, 1),
    ("PAKISTAN", "english_word", 8, 1),
    ("hello", "english_word", 5, 1),
    ("ij", "english_word", 2, 1),
    ("HELLO WORLD", "english_sentence", 10, 2),
    ("DEEP LEARNING", "english_sentence", 12, 2),
    ("AI IS AMAZING", "english_sentence", 11, 3),
    ("hello world", "english_sentence", 10, 2)
]

print("=" * 65)
print("SCRIPTVISION AI - SEGMENTATION ENGINE TEST")
print("=" * 65)

passed = 0

for index, test in enumerate(
    tests,
    start=1
):

    text, mode, expected_chars, expected_words = test

    print("\n" + "-" * 65)
    print(f"Test {index}: {text}")
    print(f"Mode: {mode}")

    try:

        image = create_test_image(text)

        result = segment_image(
            image,
            mode
        )

        detected_chars = result[
            "character_count"
        ]

        detected_words = result[
            "word_count"
        ]

        print(
            f"Characters: "
            f"{detected_chars}/{expected_chars}"
        )

        if mode != "multiple_digits":

            print(
                f"Words: "
                f"{detected_words}/{expected_words}"
            )

        cv2.imwrite(
            str(
                OUTPUT_DIR
                / f"test_{index:02d}_original.png"
            ),
            image
        )

        cv2.imwrite(
            str(
                OUTPUT_DIR
                / f"test_{index:02d}_segmented.png"
            ),
            result["annotated_image"]
        )

        assert detected_chars == expected_chars
        assert detected_words == expected_words

        language = (
            "digit"
            if mode == "multiple_digits"
            else "english"
        )

        for character in result["characters"]:

            processed = preprocess_character(
                character["image"],
                language
            )

            assert processed[
                "model_input"
            ].shape == (1, 28, 28, 1)

        print("CNN input preparation: PASSED")
        print("Segmentation: PASSED")

        passed += 1

    except Exception as error:

        print(f"Segmentation: FAILED")
        print(f"Reason: {error}")

print("\n" + "=" * 65)
print("BLANK IMAGE TEST")
print("=" * 65)

blank = np.full(
    (130, 400),
    255,
    dtype=np.uint8
)

try:

    segment_image(
        blank,
        "multiple_digits"
    )

except ValueError:

    print("Blank image rejection: PASSED")

else:

    raise AssertionError(
        "Blank image rejection failed"
    )

print("\n" + "=" * 65)
print("FINAL SEGMENTATION SUMMARY")
print("=" * 65)

print(f"Total tests: {len(tests)}")
print(f"Passed: {passed}")
print(f"Failed: {len(tests) - passed}")

print(
    f"Segmentation test success rate: "
    f"{passed / len(tests) * 100:.2f}%"
)

if passed == len(tests):

    print(
        "ALL SEGMENTATION TESTS PASSED!"
    )

else:

    print(
        "Some segmentation tests require improvement."
    )

print(f"Images saved in: {OUTPUT_DIR}")
print("=" * 65)
