import mlflow.sklearn 
import os
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

load_dotenv()

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

DATA_PATH = "data/raw/Crop_recommendation.csv"
PRODUCTION_PATH = "models/crop_model.joblib"
CANDIDATE_PATH = "models/candidate/crop_model_candidate_fair.joblib"
METRICS_PATH = "models/candidate/model_comparison.json"


def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)

    return {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_test, predictions,
                average="macro", zero_division=0
            )
        )
    }


def main():

    # 1. Load original dataset
    data = pd.read_csv(DATA_PATH)
    data = data[FEATURES + ["label"]].dropna()

    X = data[FEATURES]
    y = data["label"].astype(str)

    # 2. Reproduce original train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 3. Load reviewer-verified feedback
    db_url = os.getenv("DATABASE_URL")

    if not db_url:
        raise SystemExit("DATABASE_URL not configured.")

    connect_args = (
        {"check_same_thread": False}
        if db_url.startswith("sqlite")
        else {}
    )

    engine = create_engine(
        db_url,
        connect_args=connect_args
    )

    query = text("""
        SELECT
            n AS "N",
            p AS "P",
            k AS "K",
            temperature,
            humidity,
            ph,
            rainfall,
            actual_crop AS label
        FROM crop_feedback
        WHERE verified = TRUE
          AND actual_crop IS NOT NULL
          AND TRIM(actual_crop) <> ''
    """)

    with engine.connect() as conn:
        feedback = pd.read_sql(query, conn)

    if feedback.empty:
        raise SystemExit("No verified feedback available.")

    feedback["label"] = (
        feedback["label"].astype(str).str.strip()
    )

    allowed_labels = set(y.unique())

    invalid = sorted(
        set(feedback["label"]) - allowed_labels
    )

    if invalid:
        raise SystemExit(
            f"Invalid feedback crop labels: {invalid}"
        )

    # 4. Load production model
    production = joblib.load(PRODUCTION_PATH)

    # 5. Train fair candidate on original training data
    #    plus verified feedback.
    candidate_X = pd.concat(
        [X_train, feedback[FEATURES]],
        ignore_index=True
    )

    candidate_y = pd.concat(
        [y_train, feedback["label"]],
        ignore_index=True
    )

    candidate = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    candidate.fit(candidate_X, candidate_y)

    # 6. Evaluate both on exactly the same test records
    production_metrics = evaluate(
        production, X_test, y_test
    )

    candidate_metrics = evaluate(
        candidate, X_test, y_test
    )

    results = {
        "test_rows": len(X_test),
        "verified_feedback_rows": len(feedback),
        "production": production_metrics,
        "candidate": candidate_metrics,
        "candidate_f1_improvement": (
            candidate_metrics["f1_macro"]
            - production_metrics["f1_macro"]
        ),
        "candidate_accuracy_improvement": (
            candidate_metrics["accuracy"]
            - production_metrics["accuracy"]
        )
    }

    # 7. Save fair candidate and comparison metrics
    Path("models/candidate").mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(candidate, CANDIDATE_PATH)

    with open(METRICS_PATH, "w") as file:
        json.dump(results, file, indent=2)

    # 8. Track comparison in MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(
        "Smart_Crop_Retraining"
    )

    with mlflow.start_run(
        run_name="production_vs_candidate"
    ):

        mlflow.log_params({
            "algorithm": "RandomForestClassifier",
            "n_estimators": 300,
            "random_state": 42,
            "test_size": 0.2,
            "test_rows": len(X_test),
            "verified_feedback_rows": len(feedback)
        })

        comparison_metrics = {}

        for name, values in [
            ("production", production_metrics),
            ("candidate", candidate_metrics)
        ]:
            for metric_name, value in values.items():
                comparison_metrics[
                    f"{name}_{metric_name}"
                ] = value

        comparison_metrics[
            "candidate_f1_improvement"
        ] = results["candidate_f1_improvement"]

        comparison_metrics[
            "candidate_accuracy_improvement"
        ] = results["candidate_accuracy_improvement"]

        mlflow.log_metrics(comparison_metrics)

        # Register candidate model in MLflow Model Registry
    model_info = mlflow.sklearn.log_model(
        sk_model=candidate,
        name="candidate_model",
        registered_model_name="SmartCropRecommendation",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
            ]
        )

    # Save comparison metrics as an artifact
    mlflow.log_artifact(METRICS_PATH)

    print("\nModel registered successfully!")
    print("Model URI:", model_info.model_uri)

    # Assign candidate alias to the newly registered version
    from mlflow.tracking import MlflowClient

    client = MlflowClient(
        tracking_uri="sqlite:///mlflow.db"
    )

    versions = client.search_model_versions(
        "name='SmartCropRecommendation'"
    )

    latest_version = max(
        versions,
        key=lambda version: int(version.version)
    )

    client.set_registered_model_alias(
        name="SmartCropRecommendation",
        alias="candidate",
        version=latest_version.version
    )

    print(
        "Candidate alias assigned to version:",
        latest_version.version
    )

    print("\nMODEL COMPARISON RESULTS")
    print(json.dumps(results, indent=2))

    print("\nFair candidate saved:", CANDIDATE_PATH)
    print("Comparison saved:", METRICS_PATH)
    print("MLflow comparison run logged successfully.")


if __name__ == "__main__":
    main()
