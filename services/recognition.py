
import time

import cv2
import numpy as np

from services.model_manager import model_manager

from services.preprocessing import (
    preprocess_character,
    image_to_base64,
    convert_to_grayscale,
    decode_image_bytes,
    decode_base64_image
)

from services.segmentation import (
    segment_image,
    create_annotated_image
)


RECOGNITION_MODES = {
    "single_digit": {
        "language": "digit",
        "name": "Single Digit",
        "segmentation": False
    },
    "multiple_digits": {
        "language": "digit",
        "name": "Multiple Digits",
        "segmentation": True
    },
    "english_character": {
        "language": "english",
        "name": "English Character",
        "segmentation": False
    },
    "english_word": {
        "language": "english",
        "name": "English Word",
        "segmentation": True
    },
    "english_sentence": {
        "language": "english",
        "name": "English Sentence",
        "segmentation": True
    },
    "arabic_character": {
        "language": "arabic",
        "name": "Arabic Character",
        "segmentation": False
    },
    "urdu_character": {
        "language": "urdu",
        "name": "Urdu Character",
        "segmentation": False
    }
}


def get_recognition_modes():

    return RECOGNITION_MODES


def get_confidence_level(confidence):

    if confidence >= 90:
        return "high"

    if confidence >= 70:
        return "medium"

    return "low"


def create_processed_preview(image):

    preview = cv2.resize(
        image,
        (112, 112),
        interpolation=cv2.INTER_NEAREST
    )

    return image_to_base64(preview)


def recognize_character(
    image,
    language,
    case_mode="auto",
    index=0
):

    processed = preprocess_character(
        image,
        language
    )

    prediction = model_manager.predict(
        processed["model_input"],
        language,
        case_mode
    )

    prediction["index"] = index

    prediction["bounding_box"] = list(
        processed["bounding_box"]
    )

    prediction["processed_image"] = (
        create_processed_preview(
            processed["processed_image"]
        )
    )

    prediction["confidence_level"] = (
        get_confidence_level(
            prediction["confidence"]
        )
    )

    return prediction


def assemble_text(
    predictions,
    word_boundaries
):

    characters = []

    boundaries = set(
        word_boundaries
    )

    for index, prediction in enumerate(
        predictions
    ):

        if index in boundaries:
            characters.append(" ")

        characters.append(
            prediction["character"]
        )

    return "".join(characters)


def get_recognition_warnings(
    language,
    mode,
    confidence
):

    warnings = []

    if confidence < 70:

        warnings.append(
            "Low model confidence. "
            "Try writing more clearly."
        )

    if mode in (
        "multiple_digits",
        "english_word",
        "english_sentence"
    ):

        warnings.append(
            "Use separated characters "
            "written on a single line."
        )

    if language == "english":

        warnings.append(
            "Visually similar uppercase "
            "and lowercase letters may "
            "be confused."
        )

    if language == "arabic":

        warnings.append(
            "Only isolated Arabic "
            "characters are supported. "
            "Independent handwriting "
            "verification is pending."
        )

    if language == "urdu":

        warnings.append(
            "Only isolated Urdu "
            "characters are supported. "
            "Unicode mapping and orientation "
            "verification are pending."
        )

    return warnings


def recognize_image(
    image,
    mode,
    case_mode="auto"
):

    start = time.perf_counter()

    mode = mode.lower().strip()

    case_mode = case_mode.lower().strip()

    if mode not in RECOGNITION_MODES:

        raise ValueError(
            f"Unsupported recognition mode: {mode}"
        )

    if case_mode not in (
        "auto",
        "uppercase",
        "lowercase"
    ):

        raise ValueError(
            "Invalid English case mode"
        )

    config = RECOGNITION_MODES[mode]

    language = config["language"]

    if language != "english":
        case_mode = "auto"

    original = convert_to_grayscale(
        image
    )

    predictions = []

    word_boundaries = []

    space_threshold = 0.0

    word_count = 0

    if config["segmentation"]:

        segmentation = segment_image(
            original,
            mode
        )

        word_boundaries = segmentation[
            "word_boundaries"
        ]

        space_threshold = segmentation[
            "space_threshold"
        ]

        word_count = segmentation[
            "word_count"
        ]

        for character in segmentation[
            "characters"
        ]:

            prediction = recognize_character(
                character["image"],
                language,
                case_mode,
                character["index"]
            )

            prediction["bounding_box"] = (
                character["bounding_box"]
            )

            predictions.append(
                prediction
            )

        annotated_image = segmentation[
            "annotated_image"
        ]

    else:

        prediction = recognize_character(
            original,
            language,
            case_mode
        )

        predictions.append(
            prediction
        )

        annotated_image = (
            create_annotated_image(
                original,
                predictions
            )
        )

        if language == "english":
            word_count = 1

    if not predictions:

        raise ValueError(
            "No characters recognized"
        )

    recognized_text = assemble_text(
        predictions,
        word_boundaries
    )

    confidence_scores = [
        prediction["confidence"]
        for prediction in predictions
    ]

    average_confidence = float(
        np.mean(confidence_scores)
    )

    total_inference_time = sum(
        prediction["inference_time_ms"]
        for prediction in predictions
    )

    processing_time = (
        time.perf_counter() - start
    ) * 1000

    return {
        "success": True,
        "mode": mode,
        "mode_name": config["name"],
        "language": language,
        "recognized_text": recognized_text,
        "character_count": len(predictions),
        "word_count": word_count,
        "average_confidence": round(
            average_confidence,
            2
        ),
        "minimum_confidence": round(
            min(confidence_scores),
            2
        ),
        "maximum_confidence": round(
            max(confidence_scores),
            2
        ),
        "confidence_level": get_confidence_level(
            average_confidence
        ),
        "case_mode": case_mode,
        "direction": (
            "rtl"
            if language in ("arabic", "urdu")
            else "ltr"
        ),
        "predictions": predictions,
        "word_boundaries": word_boundaries,
        "space_threshold": space_threshold,
        "original_image": image_to_base64(
            original
        ),
        "annotated_image": image_to_base64(
            annotated_image
        ),
        "inference_time_ms": round(
            total_inference_time,
            2
        ),
        "processing_time_ms": round(
            processing_time,
            2
        ),
        "warnings": get_recognition_warnings(
            language,
            mode,
            average_confidence
        )
    }


def recognize_uploaded_image(
    image_bytes,
    mode,
    case_mode="auto"
):

    image = decode_image_bytes(
        image_bytes
    )

    return recognize_image(
        image,
        mode,
        case_mode
    )


def recognize_canvas_image(
    image_data,
    mode,
    case_mode="auto"
):

    image = decode_base64_image(
        image_data
    )

    return recognize_image(
        image,
        mode,
        case_mode
    )
