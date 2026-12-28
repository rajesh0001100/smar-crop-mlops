"""Train a candidate using original data plus reviewer-verified feedback labels.
The candidate is saved separately and never automatically replaces production.
"""
"""

import argparse, json, os
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib

from dotenv import load_dotenv

load_dotenv()

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", default="data/raw/Crop_recommendation.csv")
    ap.add_argument("--database-url", default=None)
    ap.add_argument("--output-dir", default="models/candidate")
    args = ap.parse_args()
    db_url = args.database_url or os.getenv("DATABASE_URL", "sqlite:///./crop_feedback.db")
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    engine = create_engine(db_url, connect_args=connect_args)
    original = pd.read_csv(args.original)[FEATURES + ["label"]]
    sql = text("""
"""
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
      AND TRIM(actual_crop) <> ''  """
""")
    with engine.connect() as conn:
        feedback = pd.read_sql(sql, conn)
    if feedback.empty:
        raise SystemExit("No reviewer-verified actual_crop labels found.")
    
    
    combined = pd.concat([original, feedback], ignore_index=True)
    X, y = combined[FEATURES], combined["label"].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    candidate = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=300, random_state=42,
                                               class_weight="balanced", n_jobs=-1))
    ])
    candidate.fit(Xtr, ytr)
    pred = candidate.predict(Xte)
    metrics = {"accuracy": float(accuracy_score(yte, pred)),
               "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0)),
               "rows": int(len(combined)), "verified_feedback_rows": int(len(feedback))}
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, out / "crop_model_candidate.joblib")
    (out / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("Review candidate against production before promotion.")

if __name__ == "__main__":
    main() 
"""
"""Train and track a candidate model using reviewer-verified feedback."""

import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


load_dotenv()

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--original",
        default="data/raw/Crop_recommendation.csv"
    )

    parser.add_argument(
        "--database-url",
        default=None
    )

    parser.add_argument(
        "--output-dir",
        default="models/candidate"
    )

    args = parser.parse_args()

    # Database connection
    db_url = (
        args.database_url
        or os.getenv(
            "DATABASE_URL",
            "sqlite:///./crop_feedback.db"
        )
    )

    connect_args = (
        {"check_same_thread": False}
        if db_url.startswith("sqlite")
        else {}
    )

    engine = create_engine(
        db_url,
        connect_args=connect_args
    )

    # Load original dataset
    original = pd.read_csv(args.original)[
        FEATURES + ["label"]
    ]

    # Fetch reviewer-verified feedback only
    sql = text("""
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
        feedback = pd.read_sql(sql, conn)

    if feedback.empty:
        raise SystemExit(
            "No reviewer-verified feedback labels found."
        )

    # Validate crop labels
    allowed_labels = set(
        original["label"].astype(str).str.strip()
    )

    feedback["label"] = (
        feedback["label"].astype(str).str.strip()
    )

    invalid_labels = sorted(
        set(feedback["label"]) - allowed_labels
    )

    if invalid_labels:
        raise SystemExit(
            f"Invalid crop labels: {invalid_labels}. "
            "Correct or unverify these records first."
        )

    # Combine datasets
    combined = pd.concat(
        [original, feedback],
        ignore_index=True
    )

    X = combined[FEATURES]
    y = combined["label"].astype(str)

    # Train-test split
    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Random Forest pipeline
    candidate = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        )
    ])

    # MLflow configuration
    # Configure MLflow using SQLite backend
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(
        "Smart_Crop_Retraining"
    )

    with mlflow.start_run(
        run_name="feedback_based_retraining"
    ):

        # Train model
        candidate.fit(Xtr, ytr)

        # Evaluate model
        predictions = candidate.predict(Xte)

        metrics = {
            "accuracy": float(
                accuracy_score(yte, predictions)
            ),
            "f1_macro": float(
                f1_score(
                    yte,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "rows": int(len(combined)),
            "verified_feedback_rows": int(len(feedback))
        }

        # Log parameters
        mlflow.log_params({
            "model": "RandomForestClassifier",
            "n_estimators": 300,
            "random_state": 42,
            "class_weight": "balanced",
            "test_size": 0.2,
            "training_rows": len(Xtr),
            "test_rows": len(Xte)
        })

        # Log metrics
        mlflow.log_metrics({
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "total_rows": metrics["rows"],
            "verified_feedback_rows":
                metrics["verified_feedback_rows"]
        })

        # Save candidate artifacts
        output_dir = Path(args.output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        model_path = (
            output_dir / "crop_model_candidate.joblib"
        )

        metrics_path = (
            output_dir / "candidate_metrics.json"
        )

        joblib.dump(candidate, model_path)

        metrics_path.write_text(
            json.dumps(metrics, indent=2)
        )

        # Log files to MLflow
        mlflow.log_artifact(
            str(model_path),
            artifact_path="candidate"
        )

        mlflow.log_artifact(
            str(metrics_path),
            artifact_path="candidate"
        )

        mlflow.set_tag(
            "training_type",
            "verified_feedback_retraining"
        )

        print("\nCandidate training completed!")
        print(json.dumps(metrics, indent=2))

        print("\nMLflow run ID:")
        print(mlflow.active_run().info.run_id)

        print("\nCandidate model saved at:")
        print(model_path)

        print("\nMLflow tracking directory: ./mlruns")


if __name__ == "__main__":
    main()

