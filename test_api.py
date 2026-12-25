
import io
import json
import base64

from pathlib import Path

import cv2
import numpy as np

from app import app

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    BASE_DIR
    / "static"
    / "images"
    / "api_tests"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

client = app.test_client()

results = []


def run_test(name, function):

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    try:

        function()

        results.append({
            "test": name,
            "status": "PASSED"
        })

        print("Status: PASSED")

    except Exception as error:

        results.append({
            "test": name,
            "status": "FAILED",
            "error": str(error)
        })

        print(f"Error: {error}")
        print("Status: FAILED")


def create_image(text="7"):

    image = np.full(
        (180, 500),
        255,
        dtype=np.uint8
    )

    cv2.putText(
        image,
        text,
        (30, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        3,
        0,
        7,
        cv2.LINE_AA
    )

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    assert success

    return encoded.tobytes()


def test_health():

    response = client.get(
        "/api/health"
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["success"]
    assert data["status"] == "running"
    assert data["available_models"] == 4

    print(f"Server: {data['status']}")
    print(f"Available models: {data['available_models']}")


def test_models():

    response = client.get(
        "/api/models"
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["models"]) == 4

    for language, model in data["models"].items():

        assert model["available"]

        print(
            f"{language}: "
            f"{model['classes']} classes"
        )


def test_modes():

    response = client.get(
        "/api/modes"
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["modes"]) == 7

    print(
        f"Recognition modes: "
        f"{len(data['modes'])}"
    )


def test_upload():

    response = client.post(
        "/api/recognize/upload",
        data={
            "image": (
                io.BytesIO(create_image("7")),
                "digit.png"
            ),
            "mode": "single_digit",
            "case_mode": "auto"
        },
        content_type="multipart/form-data"
    )

    data = response.get_json()

    assert response.status_code == 200, data
    assert data["success"]
    assert data["character_count"] == 1
    assert data["input_source"] == "upload"

    print(
        f"Prediction: "
        f"{data['recognized_text']}"
    )

    print(
        f"Confidence: "
        f"{data['average_confidence']}%"
    )


def test_multiple_digits():

    response = client.post(
        "/api/recognize/upload",
        data={
            "image": (
                io.BytesIO(create_image("299")),
                "number.png"
            ),
            "mode": "multiple_digits"
        },
        content_type="multipart/form-data"
    )

    data = response.get_json()

    assert response.status_code == 200, data
    assert data["success"]
    assert data["character_count"] == 3

    print(
        f"Prediction: "
        f"{data['recognized_text']}"
    )

    print(
        f"Detected digits: "
        f"{data['character_count']}"
    )


def test_canvas():

    encoded = base64.b64encode(
        create_image("A")
    ).decode("utf-8")

    response = client.post(
        "/api/recognize/canvas",
        json={
            "image": (
                "data:image/png;base64,"
                + encoded
            ),
            "mode": "english_character",
            "case_mode": "uppercase"
        }
    )

    data = response.get_json()

    assert response.status_code == 200, data
    assert data["success"]
    assert data["input_source"] == "canvas"
    assert data["character_count"] == 1

    print(
        f"Prediction: "
        f"{data['recognized_text']}"
    )

    print(
        f"Confidence: "
        f"{data['average_confidence']}%"
    )


def test_missing_image():

    response = client.post(
        "/api/recognize/upload",
        data={
            "mode": "single_digit"
        }
    )

    assert response.status_code == 400
    assert not response.get_json()["success"]

    print("Missing image correctly rejected")


def test_invalid_extension():

    response = client.post(
        "/api/recognize/upload",
        data={
            "image": (
                io.BytesIO(b"invalid file"),
                "invalid.txt"
            ),
            "mode": "single_digit"
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400

    print("Unsupported file correctly rejected")


def test_invalid_mode():

    response = client.post(
        "/api/recognize/upload",
        data={
            "image": (
                io.BytesIO(create_image()),
                "test.png"
            ),
            "mode": "invalid_mode"
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400

    print("Invalid recognition mode rejected")


def test_invalid_canvas():

    response = client.post(
        "/api/recognize/canvas",
        json={
            "image": "invalid-base64-data",
            "mode": "single_digit"
        }
    )

    assert response.status_code == 400

    print("Invalid canvas image rejected")


def test_blank_image():

    image = np.full(
        (180, 300),
        255,
        dtype=np.uint8
    )

    success, encoded = cv2.imencode(
        ".png",
        image
    )

    assert success

    response = client.post(
        "/api/recognize/upload",
        data={
            "image": (
                io.BytesIO(encoded.tobytes()),
                "blank.png"
            ),
            "mode": "single_digit"
        },
        content_type="multipart/form-data"
    )

    assert response.status_code == 400

    print("Blank image correctly rejected")


def test_not_found():

    response = client.get(
        "/api/nonexistent"
    )

    assert response.status_code == 404

    print("404 error handling: working")


def test_release_model():

    response = client.post(
        "/api/models/release"
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["active_model"] is None

    status = client.get(
        "/api/models"
    ).get_json()

    assert status["active_model"] is None

    assert not any(
        model["loaded"]
        for model in status["models"].values()
    )

    print("Active model successfully released")


print("=" * 60)
print("SCRIPTVISION AI - FLASK API TEST")
print("=" * 60)

tests = [
    ("Health Check API", test_health),
    ("Model Availability API", test_models),
    ("Recognition Modes API", test_modes),
    ("Image Upload API", test_upload),
    ("Multiple Digit API", test_multiple_digits),
    ("Canvas Recognition API", test_canvas),
    ("Missing Image Validation", test_missing_image),
    ("Invalid File Validation", test_invalid_extension),
    ("Invalid Mode Validation", test_invalid_mode),
    ("Invalid Canvas Validation", test_invalid_canvas),
    ("Blank Image Validation", test_blank_image),
    ("404 Error Handling", test_not_found),
    ("Model Release API", test_release_model)
]

for name, function in tests:

    run_test(
        name,
        function
    )

passed = sum(
    result["status"] == "PASSED"
    for result in results
)

summary = {
    "total_tests": len(tests),
    "passed": passed,
    "failed": len(tests) - passed,
    "results": results
}

with open(
    OUTPUT_DIR / "api_test_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 60)
print("FINAL API VERIFICATION SUMMARY")
print("=" * 60)

print(f"Total tests: {len(tests)}")
print(f"Passed: {passed}")
print(f"Failed: {len(tests) - passed}")

print(
    f"API test success rate: "
    f"{passed / len(tests) * 100:.2f}%"
)

if passed == len(tests):

    print("ALL FLASK API TESTS PASSED!")
    print("Backend ready for frontend integration.")

else:

    print("Some API tests require troubleshooting.")

print(f"Report saved in: {OUTPUT_DIR}")
print("=" * 60)
