
import json
import math
import csv

from flask import Blueprint, jsonify, send_from_directory

from config import (
    MODEL_CONFIG,
    get_results_path,
    get_graphs_path
)


evaluation_bp = Blueprint(
    "model_evaluation",
    __name__
)


def read_json(path):

    if not path.is_file():
        return {}

    try:

        with open(path, "r", encoding="utf-8-sig") as file:

            data = json.load(file)

        return data if isinstance(data, dict) else {}

    except (OSError, ValueError):

        return {}


def get_number(data, keys):

    for key in keys:

        value = data.get(key)

        if isinstance(value, bool):
            continue

        try:

            number = float(value)

            if math.isfinite(number):
                return number

        except (TypeError, ValueError):

            continue

    return None


def get_percentage(data, keys):

    value = get_number(data, keys)

    if value is None:
        return None

    if 0 <= value <= 1:
        value *= 100

    if not 0 <= value <= 100:
        return None

    return round(value, 2)


def get_graph_title(filename):

    name = filename.rsplit(".", 1)[0]

    for prefix in (
        "digit_",
        "english_",
        "arabic_",
        "urdu_"
    ):

        if name.startswith(prefix):

            name = name[len(prefix):]
            break

    return name.replace("_", " ").title()


def get_model_evaluation(language):

    config = MODEL_CONFIG[language]

    results_path = get_results_path(language)
    graphs_path = get_graphs_path(language)

    report_names = [
        f"{language}_dataset_info.json",
        f"{language}_training_summary.json",
        f"{language}_phase_summary.json",
        f"{language}_metrics.json"
    ]

    reports = {}
    report_files = []

    for filename in report_names:

        data = read_json(
            results_path / filename
        )

        if data:

            reports.update(data)
            report_files.append(filename)
    if language == "english":

        advanced_report = read_json(
            results_path / "english_advanced_training_summary.json"
        )

        if advanced_report:

            reports["completed_epochs"] = advanced_report.get(
                "completed_epochs"
            )

            reports["best_epoch"] = advanced_report.get(
                "best_epoch"
            )

            reports["best_training_accuracy"] = advanced_report.get(
                "best_training_accuracy"
            )

            report_files.append(
                "english_advanced_training_summary.json"
            )
    accuracy_keys = [
        "test_accuracy",
        "standard_test_accuracy",
        "final_test_accuracy",
        "test_acc"
    ]

    if language == "english":

        accuracy_keys = [
            "standard_test_accuracy",
            "standard_accuracy",
            "test_accuracy"
        ]

    metrics = {
        "test_accuracy": get_percentage(
            reports,
            accuracy_keys
        ),
        "validation_accuracy": get_percentage(
            reports,
            [
                "best_validation_accuracy",
                "validation_accuracy",
                "best_val_accuracy",
                "best_val_acc"
            ]
        ),
        "training_accuracy": get_percentage(
            reports,
            [
                "best_training_accuracy",
                "training_accuracy",
                "best_train_accuracy"
            ]
        ),
        "precision": get_percentage(
            reports,
            [
                "weighted_precision",
                "precision_weighted"
            ]
        ),
        "recall": get_percentage(
            reports,
            [
                "weighted_recall",
                "recall_weighted"
            ]
        ),
        "f1_score": get_percentage(
            reports,
            [
                "weighted_f1_score",
                "weighted_f1",
                "f1_weighted"
            ]
        ),
        "macro_f1": get_percentage(
            reports,
            [
                "macro_f1_score",
                "macro_f1"
            ]
        ),
        "top3_accuracy": get_percentage(
            reports,
            [
                "top3_accuracy",
                "top_3_accuracy"
            ]
        ),
        "test_loss": get_number(
            reports,
            ["test_loss"]
        ),
        "epochs": get_number(
            reports,
            [
                "completed_epochs",
                "epochs_completed",
                "epochs_trained"
            ]
        ),
        "best_epoch": get_number(
            reports,
            ["best_epoch", "selected_epoch"]
        )
    }
    if language == "digit":

        metrics["precision"] = get_percentage(
            reports,
            ["weighted_precision", "precision"]
        )

        metrics["recall"] = get_percentage(
            reports,
            ["weighted_recall", "recall"]
        )

        metrics["f1_score"] = get_percentage(
            reports,
            ["weighted_f1_score", "f1_score"]
        )

        report_path = (
            results_path /
            "digit_classification_report.csv"
        )

        if report_path.is_file():

            with open(
                report_path,
                "r",
                encoding="utf-8-sig",
                newline=""
            ) as file:

                reader = csv.DictReader(file)

                for row in reader:

                    if row.get("Unnamed: 0", "").strip() == "macro avg":

                        metrics["macro_f1"] = get_percentage(
                            row,
                            ["f1-score"]
                        )

            report_files.append(
                "digit_classification_report.csv"
            )
    dataset = {
        "name": config["dataset"],
        "classes": config["classes"],
        "input_size": config["input_size"],
        "training_images": get_number(
            reports,
            ["training_images", "train_images", "train_samples"]
        ),
        "validation_images": get_number(
            reports,
            ["validation_images", "val_images", "val_samples"]
        ),
        "test_images": get_number(
            reports,
            ["test_images", "test_samples", "testing_images"]
        ),
        "total_images": get_number(
            reports,
            ["dataset_total_images", "total_images", "total_dataset_images"]
        )
    }

    graphs = []

    if graphs_path.is_dir():

        for path in sorted(graphs_path.iterdir()):

            if not path.is_file():
              continue

            if not path.name.lower().startswith(f"{language}_"):
              continue

            if path.suffix.lower() not in (
                ".png",
                ".jpg",
                ".jpeg",
                ".webp"
            ):
                continue

            graphs.append({
                "filename": path.name,
                "title": get_graph_title(path.name),
                "url": (
                    f"/api/evaluation/graph/"
                    f"{language}/{path.name}"
                )
            })

    available_reports = []

    if results_path.is_dir():

        for path in sorted(results_path.iterdir()):

            if not path.is_file():
             continue

            if not path.name.lower().startswith(f"{language}_"):
             continue

            if path.suffix.lower() not in (
                ".csv",
                ".json"
            ):
                continue

            available_reports.append({
                "filename": path.name,
                "title": get_graph_title(path.name),
                "url": (
                    f"/api/evaluation/report/"
                    f"{language}/{path.name}"
                )
            })

    notes = [
        "Metrics are loaded from exported training reports.",
        "Dataset test accuracy is different from real-world handwriting accuracy."
    ]

    if language == "english":

        notes.append(
            "Uppercase and lowercase classification "
            "can be affected by visually similar characters."
        )

    if language == "arabic":

        notes.append(
            "Only isolated Arabic characters are supported."
        )

    if language == "urdu":

        notes.append(
            "Urdu evaluation used a cleaned official test "
            "subset. Unicode mapping and orientation "
            "verification remain pending."
        )

    return {
        "language": language,
        "name": config["name"],
        "dataset": dataset,
        "metrics": metrics,
        "graphs": graphs,
        "reports": available_reports,
        "metric_source_files": report_files,
        "notes": notes
    }


@evaluation_bp.route("/api/evaluation")
def evaluation_summary():

    models = {}
    errors = {}

    for language in MODEL_CONFIG:

        try:

            models[language] = get_model_evaluation(
                language
            )

        except Exception as error:

            errors[language] = str(error)

    return jsonify({
        "success": bool(models),
        "models": models,
        "errors": errors
    })


@evaluation_bp.route(
    "/api/evaluation/graph/<language>/<filename>"
)
def evaluation_graph(language, filename):

    if language not in MODEL_CONFIG:

        return jsonify({
            "success": False,
            "error": "Unknown model"
        }), 404

    if not filename.lower().endswith(
        (".png", ".jpg", ".jpeg", ".webp")
    ):

        return jsonify({
            "success": False,
            "error": "Unsupported graph format"
        }), 400

    return send_from_directory(
        get_graphs_path(language),
        filename
    )


@evaluation_bp.route(
    "/api/evaluation/report/<language>/<filename>"
)
def evaluation_report(language, filename):

    if language not in MODEL_CONFIG:

        return jsonify({
            "success": False,
            "error": "Unknown model"
        }), 404

    if not filename.lower().endswith(
        (".csv", ".json")
    ):

        return jsonify({
            "success": False,
            "error": "Unsupported report format"
        }), 400

    return send_from_directory(
        get_results_path(language),
        filename,
        as_attachment=True
    )
