import os, json, argparse
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

def train(data_path, output_dir="models", run_mlflow=True):
    data = pd.read_csv(data_path)
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    data = data[FEATURES + [TARGET]].dropna()
    X, y = data[FEATURES], data[TARGET].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=300, random_state=42,
                                               class_weight="balanced", n_jobs=-1))
    ])
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "accuracy": float(accuracy_score(yte, pred)),
        "precision_macro": float(precision_score(yte, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yte, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0)),
        "train_rows": int(len(Xtr)), "test_rows": int(len(Xte)),
        "classes": sorted(y.unique().tolist())
    }
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "crop_model.joblib")
    metadata = {"model_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "features": FEATURES, "target": TARGET,
        "algorithm": "RandomForestClassifier", "metrics": metrics}
    (out / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metrics, indent=2))
    if run_mlflow:
        try:
            import mlflow
            import mlflow.sklearn
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "./mlruns"))
            mlflow.set_experiment("smart-crop-recommendation")
            with mlflow.start_run():
                mlflow.log_params({"algorithm": "RandomForestClassifier",
                    "n_estimators": 300, "test_size": 0.2, "random_state": 42})
                mlflow.log_metrics({k: v for k, v in metrics.items()
                                    if isinstance(v, (int, float))})
                mlflow.sklearn.log_model(model, name="crop-recommendation-model")
                mlflow.log_artifact(str(out / "model_metadata.json"))
        except Exception as exc:
            print(f"MLflow logging skipped; training succeeded: {exc}")
    return model, metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/Crop_recommendation.csv")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()
    train(args.data, args.output_dir)
