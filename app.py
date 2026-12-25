
from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from werkzeug.exceptions import RequestEntityTooLarge

from config import (
    APP_NAME,
    APP_VERSION,
    HOST,
    PORT,
    DEBUG,
    MAX_CONTENT_LENGTH,
    ALLOWED_EXTENSIONS,
    MODEL_CONFIG
)

from services.model_manager import model_manager

from services.evaluation import evaluation_bp

from services.recognition import (
    get_recognition_modes,
    recognize_uploaded_image,
    recognize_canvas_image
)


app = Flask(__name__)

app.register_blueprint(evaluation_bp)

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

app.json.ensure_ascii = False
app.json.sort_keys = False


def success_response(data=None, status=200):

    response = {
        "success": True
    }

    if data:
        response.update(data)

    return jsonify(response), status


def error_response(message, status=400):

    return jsonify({
        "success": False,
        "error": str(message)
    }), status


def allowed_file(filename):

    if not filename:
        return False

    extension = Path(filename).suffix.lower()

    return extension.lstrip(".") in ALLOWED_EXTENSIONS


def validate_mode(mode):

    if not isinstance(mode, str):
        raise ValueError("Invalid recognition mode")

    mode = mode.lower().strip()

    if mode not in get_recognition_modes():
        raise ValueError("Unsupported recognition mode")

    return mode


def validate_case_mode(case_mode):

    if not isinstance(case_mode, str):
        raise ValueError("Invalid case mode")

    case_mode = case_mode.lower().strip()

    if case_mode not in (
        "auto",
        "uppercase",
        "lowercase"
    ):
        raise ValueError("Invalid English case mode")

    return case_mode


@app.context_processor
def inject_global_variables():

    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION
    }


@app.route("/")
def home():

    return render_template(
        "index.html",
        models=MODEL_CONFIG
    )


@app.route("/recognition")
def recognition_page():

    return render_template(
        "recognition.html",
        modes=get_recognition_modes()
    )


@app.route("/evaluation")
def evaluation_page():

    return render_template(
        "evaluation.html",
        models=MODEL_CONFIG
    )


@app.route("/about")
def about_page():

    return render_template(
        "about.html"
    )


@app.route("/api/health", methods=["GET"])
def health_check():

    status = model_manager.get_status()

    available_models = sum(
        model["available"]
        for model in status["models"].values()
    )

    return success_response({
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "device": "CPU",
        "available_models": available_models,
        "total_models": len(MODEL_CONFIG),
        "active_model": status["active_model"]
    })


@app.route("/api/models", methods=["GET"])
def get_models():

    return success_response(
        model_manager.get_status()
    )


@app.route("/api/modes", methods=["GET"])
def get_modes():

    return success_response({
        "modes": get_recognition_modes()
    })


@app.route(
    "/api/recognize/upload",
    methods=["POST"]
)
def recognize_upload():

    try:

        if "image" not in request.files:
            return error_response(
                "No image file received"
            )

        image_file = request.files["image"]

        if not image_file.filename:
            return error_response(
                "Please select an image"
            )

        if not allowed_file(image_file.filename):
            return error_response(
                "Unsupported image format. "
                "Use PNG, JPG, JPEG, BMP or WEBP."
            )

        mode = validate_mode(
            request.form.get(
                "mode",
                "single_digit"
            )
        )

        case_mode = validate_case_mode(
            request.form.get(
                "case_mode",
                "auto"
            )
        )

        image_bytes = image_file.read()

        if not image_bytes:
            return error_response(
                "Uploaded image is empty"
            )

        result = recognize_uploaded_image(
            image_bytes,
            mode,
            case_mode
        )

        result["input_source"] = "upload"

        return jsonify(result)

    except RequestEntityTooLarge:
        raise

    except ValueError as error:

        return error_response(
            error,
            400
        )

    except Exception:

        app.logger.exception(
            "Image recognition failed"
        )

        return error_response(
            "Image recognition failed. "
            "Check the server terminal.",
            500
        )


@app.route(
    "/api/recognize/canvas",
    methods=["POST"]
)
def recognize_canvas():

    try:

        data = request.get_json(
            silent=True
        )

        if not isinstance(data, dict):
            return error_response(
                "Invalid JSON request"
            )

        image_data = data.get("image")

        if not isinstance(image_data, str):
            return error_response(
                "No canvas image received"
            )

        if not image_data:
            return error_response(
                "Canvas image is empty"
            )

        mode = validate_mode(
            data.get(
                "mode",
                "single_digit"
            )
        )

        case_mode = validate_case_mode(
            data.get(
                "case_mode",
                "auto"
            )
        )

        result = recognize_canvas_image(
            image_data,
            mode,
            case_mode
        )

        result["input_source"] = "canvas"

        return jsonify(result)

    except RequestEntityTooLarge:
        raise

    except ValueError as error:

        return error_response(
            error,
            400
        )

    except Exception:

        app.logger.exception(
            "Canvas recognition failed"
        )

        return error_response(
            "Canvas recognition failed. "
            "Check the server terminal.",
            500
        )


@app.route(
    "/api/models/release",
    methods=["POST"]
)
def release_model():

    model_manager.release_model()

    return success_response({
        "message": "Active model released",
        "active_model": None
    })


@app.errorhandler(413)
def file_too_large(error):

    return error_response(
        "Image or request exceeds the 10 MB limit",
        413
    )


@app.errorhandler(404)
def page_not_found(error):

    return error_response(
        "Requested resource was not found",
        404
    )


@app.errorhandler(405)
def method_not_allowed(error):

    return error_response(
        "Request method is not allowed",
        405
    )


@app.errorhandler(500)
def internal_server_error(error):

    return error_response(
        "Internal server error",
        500
    )


if __name__ == "__main__":

    print("=" * 60)
    print("SCRIPTVISION AI")
    print("Multilingual Handwritten Recognition System")
    print("=" * 60)

    print(f"Application Version: {APP_VERSION}")
    print("Inference Device: CPU")
    print("Recognition Models: 4")
    print("Recognition Modes: 7")
    print(f"Server URL: http://{HOST}:{PORT}")
    print("Models will be loaded on demand.")
    print("=" * 60)

    app.run(
        host=HOST,
        port=PORT,
        debug=DEBUG,
        threaded=True,
        use_reloader=False
    )
