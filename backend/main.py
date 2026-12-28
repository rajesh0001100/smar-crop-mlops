import os, json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from backend.database import init_db, get_db, Feedback
from backend.schemas import CropFeatures, PredictionResponse, FeedbackCreate

from sqlalchemy import select
from backend.database import (
    init_db,
    get_db,
    Feedback,
    PredictionLog
)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/crop_model.joblib"))
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
DISCLAIMER = ("Educational recommendation only. Validate local soil, weather, water, "
              "season and agronomic conditions with a qualified agricultural expert.")

app = FastAPI(title="Smart Crop Recommendation API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"]
)
_model = None
_metadata = {}

@app.on_event("startup")
def startup():
    global _model, _metadata
    init_db()
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        metadata_path = MODEL_PATH.with_name("model_metadata.json")
        if metadata_path.exists():
            _metadata = json.loads(metadata_path.read_text())
    else:
        print(f"Model not found at {MODEL_PATH}; run python training/train.py")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    features: CropFeatures,
    db: Session = Depends(get_db)
):
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded."
        )

    row = pd.DataFrame(
        [[getattr(features, f) for f in FEATURES]],
        columns=FEATURES
    )

    crop = str(_model.predict(row)[0])

    version = str(
        _metadata.get("model_version", "local-unversioned")
    )

    # Log prediction inputs in PostgreSQL
    try:
        log = PredictionLog(
            N=features.N,
            P=features.P,
            K=features.K,
            temperature=features.temperature,
            humidity=features.humidity,
            ph=features.ph,
            rainfall=features.rainfall,
            predicted_crop=crop,
            model_version=version
        )

        db.add(log)
        db.commit()

    except Exception as exc:
        db.rollback()
        print("Prediction logging failed:", exc)

    return PredictionResponse(
        recommended_crop=crop,
        model_version=version,
        disclaimer=DISCLAIMER
    )


@app.post("/feedback")
def create_feedback(payload: FeedbackCreate, db: Session = Depends(get_db)):
    feedback_data = payload.model_dump(exclude={"verified"})

    item = Feedback(
        **feedback_data,
        verified=False
    )

    db.add(item)
    db.commit()
    db.refresh(item)

    return {
        "status": "saved",
        "feedback_id": item.id,
        "verified": item.verified,
        "note": "Feedback saved. Awaiting trusted reviewer verification."
    }
@app.get("/feedback/summary")
def feedback_summary(db: Session = Depends(get_db)):
    total = db.query(Feedback).count()
    verified = db.query(Feedback).filter(
        Feedback.verified.is_(True), Feedback.actual_crop.is_not(None)).count()
    return {"total_feedback_records": total, "verified_labeled_records": verified}

@app.patch("/feedback/{feedback_id}/verify")
def verify_feedback(
    feedback_id: int,
    db: Session = Depends(get_db)
):
    item = db.query(Feedback).filter(
        Feedback.id == feedback_id
    ).first()

    if item is None:
        raise HTTPException(
            status_code=404,
            detail="Feedback record not found"
        )

    if not item.actual_crop or not item.actual_crop.strip():
        raise HTTPException(
            status_code=400,
            detail="Actual crop label is required before verification"
        )

    item.verified = True

    db.commit()
    db.refresh(item)

    return {
        "status": "verified",
        "feedback_id": item.id,
        "actual_crop": item.actual_crop,
        "verified": item.verified
    }