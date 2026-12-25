
import json
import pandas as pd

from config import (
    get_results_path,
    get_graphs_path
)

from services.evaluation import get_model_evaluation


for language in ["digit", "english", "arabic", "urdu"]:

    print("\n" + "=" * 65)
    print(language.upper() + " MODEL")
    print("=" * 65)

    results_path = get_results_path(language)

    evaluation = get_model_evaluation(language)

    print("\nFiltered graphs:", len(evaluation["graphs"]))
    print("Filtered reports:", len(evaluation["reports"]))

    print("\nGraph filenames:")

    for graph in evaluation["graphs"]:
        print(" ", graph["filename"])

    if language not in ["digit", "english"]:
        continue

    for path in sorted(results_path.glob(f"{language}_*.json")):

        if not any(
            word in path.stem
            for word in [
                "metrics",
                "summary",
                "selection"
            ]
        ):
            continue

        print("\nJSON FILE:", path.name)

        try:

            with open(path, "r", encoding="utf-8-sig") as file:
                data = json.load(file)

            if isinstance(data, dict):

                for key, value in data.items():

                    if isinstance(
                        value,
                        (int, float, str, bool)
                    ):

                        print(f"{key}: {value}")

                    elif isinstance(value, dict):

                        print(f"{key}: {list(value.keys())}")

        except Exception as error:

            print("Error:", error)

    report_path = (
        results_path /
        f"{language}_classification_report.csv"
    )

    if report_path.is_file():

        print("\nCLASSIFICATION REPORT:")

        report = pd.read_csv(report_path)

        print(report.tail(6).to_string(index=False))

    else:

        print("\nClassification report not found.")


print("\n" + "=" * 65)
print("EVALUATION INSPECTION COMPLETED")
print("=" * 65)
