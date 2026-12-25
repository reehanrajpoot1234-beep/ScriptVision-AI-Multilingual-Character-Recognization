
import base64
import binascii
import io

import cv2
import numpy as np

from PIL import Image, ImageOps

from config import (
    MAX_IMAGE_DIMENSION,
    MAX_CONTENT_LENGTH,
    get_model_config
)


def decode_image_bytes(image_bytes):

    if not image_bytes:
        raise ValueError("No image received")

    if len(image_bytes) > MAX_CONTENT_LENGTH:
        raise ValueError("Image exceeds maximum allowed size")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:

            if image.width * image.height > 25000000:
                raise ValueError("Image resolution is too large")

            image = ImageOps.exif_transpose(image)

            image = image.convert("RGBA")

            background = Image.new(
                "RGBA",
                image.size,
                (255, 255, 255, 255)
            )

            image = Image.alpha_composite(
                background,
                image
            ).convert("RGB")

            image.thumbnail(
                (
                    MAX_IMAGE_DIMENSION,
                    MAX_IMAGE_DIMENSION
                ),
                Image.Resampling.LANCZOS
            )

            image = np.array(image)

            return cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

    except Exception as error:
        raise ValueError(
            f"Unable to decode image: {error}"
        ) from error


def decode_base64_image(data):

    if not isinstance(data, str) or not data:
        raise ValueError("Invalid canvas image")

    if data.startswith("data:"):

        if "," not in data:
            raise ValueError("Invalid image data URL")

        data = data.split(",", 1)[1]

    if len(data) > MAX_CONTENT_LENGTH * 2:
        raise ValueError("Canvas image is too large")

    try:
        image_bytes = base64.b64decode(
            data,
            validate=True
        )

    except (ValueError, binascii.Error) as error:
        raise ValueError(
            "Invalid Base64 image"
        ) from error

    return decode_image_bytes(image_bytes)


def convert_to_grayscale(image):

    if image is None:
        raise ValueError("Image is empty")

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Image is empty")

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid values")

    image = image.astype(np.float32)

    if image.min() < 0 or image.max() > 255:
        raise ValueError("Invalid image pixel range")

    if image.max() <= 1:
        image = image * 255

    image = np.clip(
        image,
        0,
        255
    ).astype(np.uint8)

    if image.ndim == 2:
        gray = image

    elif image.ndim == 3:

        channels = image.shape[2]

        if channels == 1:
            gray = image[:, :, 0]

        elif channels == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        elif channels == 4:

            alpha = (
                image[:, :, 3:4].astype(np.float32)
                / 255.0
            )

            background = np.full(
                image[:, :, :3].shape,
                255,
                dtype=np.float32
            )

            composite = (
                image[:, :, :3].astype(np.float32) * alpha
                + background * (1 - alpha)
            ).astype(np.uint8)

            gray = cv2.cvtColor(
                composite,
                cv2.COLOR_BGR2GRAY
            )

        else:
            raise ValueError("Unsupported image channels")

    else:
        raise ValueError("Unsupported image dimensions")

    if min(gray.shape) < 2:
        raise ValueError("Image dimensions are too small")

    return gray


def correct_background(gray):

    border = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1]
    ])

    if np.mean(border) > 127.5:
        gray = cv2.bitwise_not(gray)

    return gray


def prepare_binary_image(image):

    gray = convert_to_grayscale(image)

    if np.ptp(gray.astype(np.float32)) < 10:
        raise ValueError(
            "Blank image detected. Please write something."
        )

    gray = correct_background(gray)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    if cv2.countNonZero(binary) < 3:
        raise ValueError("No handwriting detected")

    return gray, binary


def crop_handwriting(gray, binary):

    coordinates = cv2.findNonZero(binary)

    if coordinates is None:
        raise ValueError("No handwriting found")

    x, y, width, height = cv2.boundingRect(
        coordinates
    )

    cropped = gray[
        y:y + height,
        x:x + width
    ]

    if cropped.size == 0:
        raise ValueError("Unable to crop handwriting")

    return cropped, (x, y, width, height)


def resize_and_center(
    image,
    target_size,
    character_size
):

    height, width = image.shape

    if height == 0 or width == 0:
        raise ValueError("Invalid character dimensions")

    scale = character_size / max(
        height,
        width
    )

    new_width = max(
        1,
        int(round(width * scale))
    )

    new_height = max(
        1,
        int(round(height * scale))
    )

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    canvas = np.zeros(
        (target_size, target_size),
        dtype=np.uint8
    )

    x_offset = (
        target_size - new_width
    ) // 2

    y_offset = (
        target_size - new_height
    ) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def center_digit_mass(image):

    moments = cv2.moments(image)

    if moments["m00"] == 0:
        return image

    center_x = (
        moments["m10"] / moments["m00"]
    )

    center_y = (
        moments["m01"] / moments["m00"]
    )

    target_x = (
        image.shape[1] - 1
    ) / 2

    target_y = (
        image.shape[0] - 1
    ) / 2

    shift_x = target_x - center_x
    shift_y = target_y - center_y

    matrix = np.float32([
        [1, 0, shift_x],
        [0, 1, shift_y]
    ])

    centered = cv2.warpAffine(
        image,
        matrix,
        (
            image.shape[1],
            image.shape[0]
        ),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return centered


def preprocess_character(image, language):

    language = language.lower().strip()

    config = get_model_config(language)

    target_size = config["input_size"]

    character_size = (
        20
        if language in ("digit", "english")
        else 26
    )

    gray, binary = prepare_binary_image(image)

    if language == "english":
        source = binary
    else:
        source = gray

    cropped, bounding_box = crop_handwriting(
        source,
        binary
    )

    centered = resize_and_center(
        cropped,
        target_size,
        character_size
    )

    if language == "digit":
        centered = center_digit_mass(centered)

    normalized = (
        centered.astype(np.float32) / 255.0
    )

    if np.ptp(normalized) < 0.01:
        raise ValueError(
            "No valid character after preprocessing"
        )

    model_input = normalized.reshape(
        1,
        target_size,
        target_size,
        1
    )

    return {
        "model_input": model_input,
        "processed_image": centered,
        "grayscale_image": gray,
        "binary_image": binary,
        "bounding_box": bounding_box,
        "language": language,
        "input_size": target_size
    }


def image_to_base64(image):

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    if not success:
        raise ValueError("Unable to encode image")

    encoded_string = base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")

    return (
        "data:image/png;base64,"
        + encoded_string
    )
