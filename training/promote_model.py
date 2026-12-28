
import json
import shutil
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "SmartCropRecommendation"

PRODUCTION_PATH = Path("models/crop_model.joblib")
BACKUP_PATH = Path("models/backup/crop_model_previous.joblib")

CANDIDATE_PATH = Path(
    "models/candidate/crop_model_candidate_fair.joblib"
)

METRICS_PATH = Path(
    "models/candidate/model_comparison.json"
)


def main():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    # Check required files
    if not CANDIDATE_PATH.exists():
        raise SystemExit("Candidate model not found.")

    if not PRODUCTION_PATH.exists():
        raise SystemExit("Production model not found.")

    if not METRICS_PATH.exists():
        raise SystemExit("Comparison metrics not found.")

    # Read comparison results
    with open(METRICS_PATH) as file:
        results = json.load(file)

    production_f1 = results["production"]["f1_macro"]
    candidate_f1 = results["candidate"]["f1_macro"]

    production_accuracy = results["production"]["accuracy"]
    candidate_accuracy = results["candidate"]["accuracy"]

    print("Production F1:", production_f1)
    print("Candidate F1:", candidate_f1)

    # Conservative promotion rule
    if candidate_f1 <= production_f1:
        raise SystemExit(
            "Promotion rejected: candidate has not improved "
            "macro F1 over production."
        )

    if candidate_accuracy < production_accuracy:
        raise SystemExit(
            "Promotion rejected: candidate accuracy is lower."
        )

    # Get registered candidate version
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    candidate_versions = [
        version for version in versions
        if "candidate" in version.aliases
    ]

    if not candidate_versions:
        raise SystemExit(
            "No registered candidate alias found."
        )

    candidate_version = candidate_versions[0].version

    # Backup current production model
    BACKUP_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        PRODUCTION_PATH,
        BACKUP_PATH
    )

    # Copy candidate to production path
    shutil.copy2(
        CANDIDATE_PATH,
        PRODUCTION_PATH
    )

    # Assign production alias
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="production",
        version=candidate_version
    )

    print("\nCandidate promoted successfully!")
    print("Production model version:", candidate_version)
    print("Previous model backup:", BACKUP_PATH)


if __name__ == "__main__":
    main()
