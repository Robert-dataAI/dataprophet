import json
import pytest 
from fastapi.testclient import TestClient
import main

@pytest.fixture(scope="module") 

def client(): 
    with TestClient(main.app) as test_client: yield test_client


# =====================================================
# 1. Health endpoint
# =====================================================

def test_health_endpoint(client): 
    """Check that the API is running."""

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "ok"
    assert result["model"] == "DataProphet_RandomForest"
    assert result["alias"] == "champion"


# =====================================================
# 2. Prediction endpoint
# =====================================================

def test_predict_valid_data(client): 
    """Check that the model generates a valid prediction."""

    payload = {
        "genre_bota": "Tilia",
        "espece": "henryana",
        "stadededeveloppement": "Arbre jeune",
        "hauteurarbre": "Moins de 10 m",
        "typenature": "Libre",
        "latitude": 45.167347,
        "longitude": 5.740972,
    }

    response = client.post("/api/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result["prediction"], float)
    assert "label" in result
    assert result["prediction"] > 0


# =====================================================
# 3. Input validation
# =====================================================

def test_missing_required_field(client): 
    """Check that missing fields are rejected."""
    
    payload = {
    "espece": "henryana",
    "stadededeveloppement": "Arbre jeune",
    "hauteurarbre": "Moins de 10 m",
    "typenature": "Libre",
    "latitude": 45.167347,
    "longitude": 5.740972,
    }

    response = client.post("/api/predict", json=payload)

    assert response.status_code == 422


def test_invalid_latitude(client): 
    """Check that invalid coordinates are rejected."""

    payload = {
        "genre_bota": "Tilia",
        "espece": "henryana",
        "stadededeveloppement": "Arbre jeune",
        "hauteurarbre": "Moins de 10 m",
        "typenature": "Libre",
        "latitude": 150,
        "longitude": 5.740972,
    }

    response = client.post("/api/predict", json=payload)

    assert response.status_code == 422


def test_unknown_category(client): 
    """Check that unknown categories are accepted."""

    payload = {
        "genre_bota": "CategoriaDesconocida",
        "espece": "henryana",
        "stadededeveloppement": "Arbre jeune",
        "hauteurarbre": "Moins de 10 m",
        "typenature": "Libre",
        "latitude": 45.167347,
        "longitude": 5.740972,
    }

    response = client.post("/api/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result["prediction"], float)
    assert "label" in result


# =====================================================
# 4. Prometheus metrics endpoint
# =====================================================

def test_metrics_endpoint(client):

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "dataprophet_predictions_total" in response.text
    assert "dataprophet_prediction_duration_seconds" in response.text


# =====================================================
# 5. User feedback endpoint
# =====================================================

def test_helpdata_endpoint(client, tmp_path, monkeypatch): 
    """Check that user feedback is saved as JSON."""

    monkeypatch.setattr(main, "FEEDBACK_DIR", tmp_path)

    payload = {
        "predicted_value": 2015.0,
        "actual_value": 2012.0,
        "comment": "The actual planting year is 2012."
    }

    response = client.post("/api/helpdata", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"
    assert result["feedback_id"].startswith("feedback_")

    # Check that the JSON file was created
    files = list(tmp_path.glob("*.json"))

    assert len(files) == 1

    with files[0].open(encoding="utf-8") as file:
        saved_feedback = json.load(file)

    assert saved_feedback["predicted_value"] == 2015.0
    assert saved_feedback["actual_value"] == 2012.0
    assert saved_feedback["comment"] == payload["comment"]