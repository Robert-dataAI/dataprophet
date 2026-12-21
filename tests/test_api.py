import pytest
from fastapi.testclient import TestClient

from main_old import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Check that the API is running."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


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
