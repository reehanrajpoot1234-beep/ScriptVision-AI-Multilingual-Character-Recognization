
import cv2
import numpy as np

from config import MAX_CHARACTERS

from services.preprocessing import (
    prepare_binary_image,
    convert_to_grayscale
)


def get_connected_components(binary):

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    components = []

    for index in range(1, count):

        x, y, width, height, area = (
            stats[index]
        )

        if area < 3:
            continue

        components.append({
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "area": int(area)
        })

    return components


def merge_boxes(first, second):

    x1 = min(
        first["x"],
        second["x"]
    )

    y1 = min(
        first["y"],
        second["y"]
    )

    x2 = max(
        first["x"] + first["width"],
        second["x"] + second["width"]
    )

    y2 = max(
        first["y"] + first["height"],
        second["y"] + second["height"]
    )

    return {
        "x": x1,
        "y": y1,
        "width": x2 - x1,
        "height": y2 - y1,
        "area": first["area"] + second["area"]
    }


def extract_character(gray, box, padding=4):

    x = box["x"]
    y = box["y"]
    width = box["width"]
    height = box["height"]

    cropped = gray[
        y:y + height,
        x:x + width
    ]

    if cropped.size == 0:
        raise ValueError("Invalid character crop")

    return cv2.copyMakeBorder(
        cropped,
        padding,
        padding,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=0
    )


def validate_character_count(boxes):

    if not boxes:
        raise ValueError(
            "No valid characters detected"
        )

    if len(boxes) > MAX_CHARACTERS:
        raise ValueError(
            f"Maximum {MAX_CHARACTERS} "
            "characters are supported"
        )


def segment_digits(image):

    gray, binary = prepare_binary_image(image)

    components = get_connected_components(
        binary
    )

    if not components:
        raise ValueError("No digits detected")

    max_height = max(
        item["height"]
        for item in components
    )

    min_height = max(
        3,
        int(max_height * 0.30)
    )

    boxes = []

    for item in components:

        if (
            item["height"] >= min_height
            and item["width"] >= 2
            and item["area"] >= 8
        ):
            boxes.append(item)

    boxes.sort(
        key=lambda item: item["x"]
    )

    validate_character_count(boxes)

    characters = []

    for index, box in enumerate(boxes):

        characters.append({
            "index": index,
            "image": extract_character(
                gray,
                box
            ),
            "bounding_box": [
                box["x"],
                box["y"],
                box["width"],
                box["height"]
            ]
        })

    return characters


def horizontal_distance(first, second):

    first_left = first["x"]

    first_right = (
        first["x"] + first["width"]
    )

    second_left = second["x"]

    second_right = (
        second["x"] + second["width"]
    )

    return max(
        0,
        second_left - first_right,
        first_left - second_right
    )


def vertical_distance(first, second):

    first_top = first["y"]

    first_bottom = (
        first["y"] + first["height"]
    )

    second_top = second["y"]

    second_bottom = (
        second["y"] + second["height"]
    )

    return max(
        0,
        second_top - first_bottom,
        first_top - second_bottom
    )


def segment_english_characters(image):

    gray, binary = prepare_binary_image(image)

    components = get_connected_components(
        binary
    )

    if not components:
        raise ValueError(
            "No English characters detected"
        )

    max_height = max(
        item["height"]
        for item in components
    )

    main_components = []
    small_components = []

    for item in components:

        if (
            item["height"] >= max_height * 0.40
            and item["area"] >= 8
        ):
            main_components.append(item)

        else:
            small_components.append(item)

    if not main_components:
        raise ValueError(
            "No valid English characters detected"
        )

    for small in small_components:

        best_index = None
        best_score = float("inf")

        for index, main in enumerate(
            main_components
        ):

            horizontal_gap = horizontal_distance(
                small,
                main
            )

            vertical_gap = vertical_distance(
                small,
                main
            )

            if horizontal_gap > max_height * 0.12:
                continue

            if vertical_gap > max_height * 0.45:
                continue

            small_center = (
                small["x"] + small["width"] / 2
            )

            main_center = (
                main["x"] + main["width"] / 2
            )

            center_distance = abs(
                small_center - main_center
            )

            score = (
                horizontal_gap * 2
                + vertical_gap
                + center_distance
            )

            if score < best_score:
                best_score = score
                best_index = index

        if best_index is not None:

            main_components[best_index] = (
                merge_boxes(
                    main_components[best_index],
                    small
                )
            )

    main_components.sort(
        key=lambda item: item["x"]
    )

    validate_character_count(
        main_components
    )

    characters = []

    for index, box in enumerate(
        main_components
    ):

        characters.append({
            "index": index,
            "image": extract_character(
                gray,
                box
            ),
            "bounding_box": [
                box["x"],
                box["y"],
                box["width"],
                box["height"]
            ]
        })

    return characters


def detect_word_boundaries(characters):

    if len(characters) <= 1:
        return [], 0.0

    boxes = [
        item["bounding_box"]
        for item in characters
    ]

    heights = [
        box[3]
        for box in boxes
    ]

    median_height = float(
        np.median(heights)
    )

    gaps = []

    for index in range(len(boxes) - 1):

        current = boxes[index]
        following = boxes[index + 1]

        current_right = (
            current[0] + current[2]
        )

        gap = max(
            0,
            following[0] - current_right
        )

        gaps.append(gap)

    positive_gaps = sorted([
        gap
        for gap in gaps
        if gap > 0
    ])

    if positive_gaps:

        lower_half = positive_gaps[
            :max(1, len(positive_gaps) // 2)
        ]

        typical_gap = float(
            np.median(lower_half)
        )

    else:
        typical_gap = 0.0

    if len(gaps) == 1:
        threshold = median_height * 0.65
    else:
        threshold = max(
            typical_gap * 1.8,
            median_height * 0.45
        )

    boundaries = []

    for index, gap in enumerate(gaps):

        if gap > threshold:
            boundaries.append(index + 1)

    return boundaries, round(threshold, 2)


def group_characters_into_words(
    characters,
    boundaries
):

    words = []
    current_word = []

    boundary_set = set(boundaries)

    for index, character in enumerate(
        characters
    ):

        if index in boundary_set:

            if current_word:
                words.append(current_word)

            current_word = []

        current_word.append(character)

    if current_word:
        words.append(current_word)

    return words


def create_annotated_image(
    image,
    characters,
    words=None
):

    gray = convert_to_grayscale(image)

    annotated = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2BGR
    )

    thickness = max(
        1,
        int(max(gray.shape) / 400)
    )

    for index, character in enumerate(
        characters,
        start=1
    ):

        x, y, width, height = (
            character["bounding_box"]
        )

        cv2.rectangle(
            annotated,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 180, 0),
            thickness
        )

        cv2.putText(
            annotated,
            str(index),
            (x, max(12, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 130, 0),
            thickness,
            cv2.LINE_AA
        )

    if words:

        for word in words:

            boxes = [
                item["bounding_box"]
                for item in word
            ]

            x1 = min(box[0] for box in boxes)
            y1 = min(box[1] for box in boxes)

            x2 = max(
                box[0] + box[2]
                for box in boxes
            )

            y2 = max(
                box[1] + box[3]
                for box in boxes
            )

            cv2.rectangle(
                annotated,
                (
                    max(0, x1 - 4),
                    max(0, y1 - 4)
                ),
                (
                    min(gray.shape[1] - 1, x2 + 4),
                    min(gray.shape[0] - 1, y2 + 4)
                ),
                (255, 100, 0),
                thickness
            )

    return annotated


def segment_image(image, mode):

    mode = mode.lower().strip()

    if mode == "multiple_digits":

        characters = segment_digits(image)
        boundaries = []
        threshold = 0.0
        words = []

    elif mode in (
        "english_word",
        "english_sentence"
    ):

        characters = segment_english_characters(
            image
        )

        if mode == "english_sentence":

            boundaries, threshold = (
                detect_word_boundaries(
                    characters
                )
            )

        else:
            boundaries = []
            threshold = 0.0

        words = group_characters_into_words(
            characters,
            boundaries
        )

    else:
        raise ValueError(
            f"Unsupported segmentation mode: {mode}"
        )

    annotated = create_annotated_image(
        image,
        characters,
        words
    )

    return {
        "mode": mode,
        "characters": characters,
        "character_count": len(characters),
        "words": words,
        "word_count": len(words),
        "word_boundaries": boundaries,
        "space_threshold": threshold,
        "annotated_image": annotated
    }
