
import shutil
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "SmartCropRecommendation"

PRODUCTION_PATH = Path("models/crop_model.joblib")

BACKUP_PATH = Path(
    "models/backup/crop_model_previous.joblib"
)


def main():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    if not BACKUP_PATH.exists():
        raise SystemExit(
            "Rollback backup not found. Cannot rollback."
        )

    # Restore previous production model
    shutil.copy2(
        BACKUP_PATH,
        PRODUCTION_PATH
    )

    print("Previous production model restored.")

    # Remove production alias if assigned
    try:
        client.delete_registered_model_alias(
            name=MODEL_NAME,
            alias="production"
        )
        print("Production alias removed.")

    except Exception as exc:
        print("No production alias to remove:", exc)

    print("Rollback completed successfully.")


if __name__ == "__main__":
    main()
