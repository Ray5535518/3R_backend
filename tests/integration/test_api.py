"""Integration tests for the FastAPI Iris prediction service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from example.api import app

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
IRIS_TEST_CSV = DATA_DIR / "iris_test.csv"
IRIS_TEST_FEATURES_CSV = DATA_DIR / "iris_test_features.csv"
IRIS_BAD_CSV = DATA_DIR / "iris_bad.csv"

client = TestClient(app)


def test_health_endpoint() -> None:
    """GET /health returns HTTP 200 with status ok."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint_with_valid_csv() -> None:
    """POST /predict returns HTTP 200 with 30 Iris predictions."""
    with IRIS_TEST_CSV.open("rb") as csv_file:
        response = client.post(
            "/predict",
            files={"file": ("iris_test.csv", csv_file, "text/csv")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert "predictions" in payload
    predictions = payload["predictions"]
    assert len(predictions) == 30
    first = predictions[0]
    assert first["row_index"] == 0
    assert "sepal_length" in first
    assert first["predicted_species"] in {"setosa", "versicolor", "virginica"}
    assert 0.0 <= first["confidence"] <= 1.0


def test_predict_endpoint_with_feature_only_csv() -> None:
    """POST /predict succeeds when the uploaded CSV contains only feature columns."""
    with IRIS_TEST_FEATURES_CSV.open("rb") as csv_file:
        response = client.post(
            "/predict",
            files={"file": ("iris_test_features.csv", csv_file, "text/csv")},
        )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 30


def test_predict_endpoint_with_missing_columns_returns_422() -> None:
    """POST /predict returns HTTP 422 with filename and error detail for bad CSV."""
    with IRIS_BAD_CSV.open("rb") as csv_file:
        response = client.post(
            "/predict",
            files={"file": ("iris_bad.csv", csv_file, "text/csv")},
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "iris_bad.csv" in detail
    assert "Missing required feature column" in detail


def test_predict_endpoint_with_empty_and_non_numeric_csv_returns_422() -> None:
    """POST /predict returns HTTP 422 for empty or non-numeric uploaded CSV files."""
    empty_response = client.post(
        "/predict",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_response.status_code == 422
    assert "empty.csv" in empty_response.json()["detail"]

    bad_type_csv = (
        b"sepal_length,sepal_width,petal_length,petal_width\n" b"abc,3.5,1.4,0.2\n"
    )
    bad_type_response = client.post(
        "/predict",
        files={"file": ("bad_type.csv", bad_type_csv, "text/csv")},
    )
    assert bad_type_response.status_code == 422
    assert "bad_type.csv" in bad_type_response.json()["detail"]
