# Smart Crop Recommendation — ML + MLOps

An end-to-end multiclass crop recommendation starter project using the supplied CSV. It includes model training, FastAPI prediction API, Streamlit UI, feedback storage, MLflow tracking, drift reporting, Docker, and GitHub Actions CI.

**Agricultural limitation:** This is an educational model trained on a benchmark-style dataset, not a guarantee of crop success or a substitute for local agronomic advice. Real deployment requires locally representative data and expert validation.

## Dataset inspected
- 2,200 rows and 8 columns.
- Inputs: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.
- Target: `label`.
- 22 crop classes, 100 rows per class.
- No missing values in the supplied CSV.

## Local setup

Python 3.10 or 3.11 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python training/train.py
```

Terminal 1:
```bash
uvicorn backend.main:app --reload
```

Terminal 2:
```bash
streamlit run frontend/app.py
```

Open Streamlit at `http://localhost:8501`; API docs at `http://localhost:8000/docs`.

## Environment
Copy `.env.example` to `.env` if you need custom settings.
- `API_URL`: FastAPI URL used by Streamlit.
- `DATABASE_URL`: defaults to local SQLite; use PostgreSQL in deployment.
- `MODEL_PATH`: defaults to `models/crop_model.joblib`.
- `MLFLOW_TRACKING_URI`: defaults to `./mlruns`.

Never commit credentials or `.env`.

## Feedback and retraining
The app saves prediction inputs, predicted crop, usefulness feedback, optional actual crop, and a verification flag. A Yes/No usefulness vote is **not** a supervised training label. Only reviewer-verified records with an actual crop label are used by `training/retrain_from_feedback.py`.

That script saves a candidate model separately. It does not overwrite production. Review candidate metrics against the existing model and approve promotion deliberately. Add authentication and authorization before allowing anyone to mark labels as verified.

## MLflow
Training logs metrics, parameters, and model artifact when MLflow is available:
```bash
mlflow ui --backend-store-uri ./mlruns
```
Open `http://localhost:5000`.

## Drift monitoring
```bash
python monitoring/drift_report.py --reference data/raw/Crop_recommendation.csv --current path/to/current_inputs.csv
```
The current input file must contain the seven feature columns. Drift is an investigation signal, not proof of model degradation. Model performance monitoring requires ground-truth labels.

## Docker
```bash
docker compose up --build
```
Streamlit: `http://localhost:8501`; API docs: `http://localhost:8000/docs`.

## Deployment outline
1. Push repository to GitHub.
2. Provision managed PostgreSQL and set `DATABASE_URL` as a secret.
3. Deploy the API container to a host such as Render, Railway, or AWS.
4. Deploy Streamlit separately and set `API_URL` to the public API URL.
5. Set `CORS_ORIGINS` to the exact frontend origin.
6. Configure TLS, secrets, health checks, logging, and access controls.
7. Do not expose database credentials or model write access to the public frontend.

The GitHub workflow included here runs CI tests; provider-specific deployment credentials and steps still need configuration.

## Structure
```text
backend/       FastAPI, schemas, database
frontend/      Streamlit app
training/      model training and verified-feedback retraining
monitoring/    Evidently drift report
data/raw/      supplied dataset
tests/         API tests
models/        generated model artifacts (gitignored)
```
