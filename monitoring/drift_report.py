
import mlflow
from datetime import datetime, timezone
import os
from pathlib import Path
import json
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from evidently import Report
from evidently.presets import DataDriftPreset


load_dotenv()

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

ORIGINAL_DATA = Path("data/raw/Crop_recommendation.csv")
OUTPUT_DIR = Path("monitoring/reports")


def main():

    # Load original training data
    reference = pd.read_csv(ORIGINAL_DATA)
    reference = reference[FEATURES].dropna()

    # Connect to PostgreSQL
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise SystemExit("DATABASE_URL missing from .env")

    engine = create_engine(database_url)

    # Retrieve actual prediction inputs
    query = text("""
        SELECT
            n AS "N",
            p AS "P",
            k AS "K",
            temperature,
            humidity,
            ph,
            rainfall
        FROM prediction_logs
        ORDER BY created_at DESC
        LIMIT 500
    """)

    with engine.connect() as connection:
        current = pd.read_sql(query, connection)

    current = current[FEATURES].dropna()

    if len(current) < 2:
        raise SystemExit(
            "Not enough prediction records for drift analysis."
        )

    # Generate drift report
    report = Report(
        metrics=[
            DataDriftPreset()
        ]
    )

    snapshot = report.run(
        reference_data=reference,
        current_data=current
    )
    # Extract drift analysis results
    drift_results = snapshot.dict()

    print("\nDrift analysis results:")
    print(json.dumps(drift_results, indent=2))
    # Create reports directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save monitoring execution timestamp
    run_time = datetime.now(timezone.utc).isoformat()

    # Save report files
    html_path = OUTPUT_DIR / "data_drift_report.html"
    json_path = OUTPUT_DIR / "data_drift_report.json"

    snapshot.save_html(str(html_path))

    with open(json_path, "w", encoding="utf-8") as file:
        file.write(snapshot.json())

    # Log monitoring execution to MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Smart_Crop_Drift_Monitoring")

    with mlflow.start_run(run_name="scheduled_drift_monitoring"):

        mlflow.log_params({
            "reference_rows": len(reference),
            "current_rows": len(current),
            "monitoring_time": run_time
        })

        mlflow.log_artifact(str(html_path))
        mlflow.log_artifact(str(json_path))

        mlflow.set_tag(
            "monitoring_type",
            "prediction_data_drift"
        )

    print("Drift report saved and logged to MLflow.")
    print("\nPrediction data drift analysis completed!")
    print("Reference rows:", len(reference))
    print("Prediction rows:", len(current))
    print("HTML report:", html_path)


if __name__ == "__main__":
    main()
