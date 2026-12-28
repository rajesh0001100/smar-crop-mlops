from fastapi.testclient import TestClient
from backend.main import app

def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict_rejects_invalid_ph():
    client = TestClient(app)
    payload = {"N": 90, "P": 42, "K": 43, "temperature": 25,
               "humidity": 80, "ph": 17, "rainfall": 200}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
