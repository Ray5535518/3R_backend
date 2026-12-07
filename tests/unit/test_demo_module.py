"""Unit tests for core Iris data splitting, validation, training, and prediction."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from example.demo_module import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    evaluate_model,
    get_trained_model,
    load_iris_dataset,
    load_iris_splits,
    load_model_parameters,
    predict_csv,
    predict_dataframe,
    save_model_parameters,
    train_model,
    validate_input_dataframe,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
IRIS_TEST_CSV = DATA_DIR / "iris_test.csv"
IRIS_TEST_FEATURES_CSV = DATA_DIR / "iris_test_features.csv"
IRIS_BAD_CSV = DATA_DIR / "iris_bad.csv"
VALID_SPECIES = {"setosa", "versicolor", "virginica"}


def test_load_iris_splits_stratified_sizes() -> None:
    """Dataset of 150 rows splits cleanly into 120 train and 30 stratified test rows."""
    full_df = load_iris_dataset()
    train_df, test_df = load_iris_splits()

    assert len(full_df) == 150
    assert len(train_df) == 120
    assert len(test_df) == 30
    assert test_df[TARGET_COLUMN].value_counts().to_dict() == {
        "setosa": 10,
        "versicolor": 10,
        "virginica": 10,
    }
    assert train_df[TARGET_COLUMN].value_counts().to_dict() == {
        "setosa": 40,
        "versicolor": 40,
        "virginica": 40,
    }


def test_predict_on_30_row_testing_csv() -> None:
    """Model predicts all 30 stratified test rows with valid labels and confidences."""
    predictions = predict_csv(IRIS_TEST_CSV)

    assert len(predictions) == 30
    for idx, item in enumerate(predictions):
        assert item["row_index"] == idx
        assert item["predicted_species"] in VALID_SPECIES
        assert 0.0 <= item["confidence"] <= 1.0
        assert set(item["probabilities"].keys()) == VALID_SPECIES
        assert pytest.approx(sum(item["probabilities"].values()), abs=1e-2) == 1.0


def test_predict_on_feature_only_testing_csv() -> None:
    """Prediction works identically on a CSV without the species label column."""
    labeled_preds = predict_csv(IRIS_TEST_CSV)
    feature_only_preds = predict_csv(IRIS_TEST_FEATURES_CSV)

    assert len(feature_only_preds) == 30
    assert [p["predicted_species"] for p in feature_only_preds] == [
        p["predicted_species"] for p in labeled_preds
    ]


def test_model_accuracy_meets_threshold() -> None:
    """Trained model achieves at least 85% accuracy on the 30-row test dataset."""
    test_df = pd.read_csv(IRIS_TEST_CSV)
    model = train_model()
    accuracy = evaluate_model(test_df=test_df, model=model)

    assert accuracy >= 0.85


def test_missing_feature_columns_raises_value_error() -> None:
    """Missing required feature columns raise a descriptive ValueError."""
    with pytest.raises(ValueError, match="Missing required feature column"):
        predict_csv(IRIS_BAD_CSV)

    partial_df = pd.DataFrame({"sepal_length": [5.1], "sepal_width": [3.5]})
    with pytest.raises(ValueError, match="petal_length"):
        validate_input_dataframe(partial_df)


def test_empty_dataframe_and_empty_csv_raise_value_error() -> None:
    """Empty inputs raise ValueError."""
    empty_df = pd.DataFrame(columns=list(FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="empty"):
        predict_dataframe(empty_df)

    with pytest.raises(ValueError, match="empty"):
        predict_csv(io.StringIO(""))


def test_non_numeric_and_missing_values_raise_value_error() -> None:
    """Non-numeric, NaN, or infinite feature values raise ValueError."""
    non_numeric_df = pd.DataFrame(
        {
            "sepal_length": ["not_a_number"],
            "sepal_width": [3.5],
            "petal_length": [1.4],
            "petal_width": [0.2],
        }
    )
    with pytest.raises(ValueError, match="non-numeric"):
        validate_input_dataframe(non_numeric_df)

    nan_df = pd.DataFrame(
        {
            "sepal_length": [5.1],
            "sepal_width": [None],
            "petal_length": [1.4],
            "petal_width": [0.2],
        }
    )
    with pytest.raises(ValueError, match="missing values"):
        validate_input_dataframe(nan_df)

    inf_df = pd.DataFrame(
        {
            "sepal_length": [float("inf")],
            "sepal_width": [3.5],
            "petal_length": [1.4],
            "petal_width": [0.2],
        }
    )
    with pytest.raises(ValueError, match="non-finite"):
        validate_input_dataframe(inf_df)


def test_train_and_evaluate_require_target_column() -> None:
    """Training and evaluation require the species target column."""
    features_only = pd.read_csv(IRIS_TEST_FEATURES_CSV)

    with pytest.raises(ValueError, match="Missing target column"):
        train_model(train_df=features_only)

    with pytest.raises(ValueError, match="Missing target column"):
        evaluate_model(test_df=features_only)


def test_pretrained_model_artifact_loads_and_matches_training(tmp_path: Path) -> None:
    """Pretrained JSON parameters load cleanly and reproduce trained predictions."""
    assert DEFAULT_MODEL_PATH.exists()

    loaded_model = get_trained_model()
    fresh_model = train_model()

    test_df = pd.read_csv(IRIS_TEST_CSV)
    loaded_preds = predict_dataframe(test_df, model=loaded_model)
    fresh_preds = predict_dataframe(test_df, model=fresh_model)

    assert [item["predicted_species"] for item in loaded_preds] == [
        item["predicted_species"] for item in fresh_preds
    ]
    assert evaluate_model(test_df=test_df, model=loaded_model) >= 0.85

    roundtrip_path = save_model_parameters(fresh_model, tmp_path / "iris_model.json")
    reloaded = load_model_parameters(roundtrip_path)
    assert reloaded == fresh_model


def test_load_model_parameters_errors_on_missing_or_invalid_file(
    tmp_path: Path,
) -> None:
    """Missing or malformed model parameter files raise clear errors."""
    with pytest.raises(FileNotFoundError, match="Pretrained model file not found"):
        load_model_parameters(tmp_path / "missing_model.json")

    invalid_file = tmp_path / "invalid_model.json"
    invalid_file.write_text('{"classes": ["setosa"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key"):
        load_model_parameters(invalid_file)
