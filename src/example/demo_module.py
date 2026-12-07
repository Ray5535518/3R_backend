"""Core Iris dataset management, validation, training, and prediction logic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: tuple[str, ...] = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)
TARGET_COLUMN = "species"
RANDOM_STATE = 42
TEST_SIZE = 30
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "iris_model.json"

_RAW_COLUMN_MAPPING: dict[str, str] = {
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
}


@dataclass(frozen=True)
class PretrainedIrisModel:
    """Version-independent Iris classifier backed by saved linear parameters."""

    classes: tuple[str, ...]
    scaler_mean: tuple[float, ...]
    scaler_scale: tuple[float, ...]
    coef: tuple[tuple[float, ...], ...]
    intercept: tuple[float, ...]
    random_state: int = RANDOM_STATE
    training_samples: int = 120

    @property
    def classes_(self) -> np.ndarray:
        """Return class labels as a NumPy array for sklearn-style compatibility."""
        return np.array(self.classes, dtype=object)

    def predict_proba(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute per-class probabilities using standardized multinomial logits."""
        matrix = (
            features[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
            if isinstance(features, pd.DataFrame)
            else np.asarray(features, dtype=float)
        )
        mean = np.asarray(self.scaler_mean, dtype=float)
        scale = np.asarray(self.scaler_scale, dtype=float)
        coef = np.asarray(self.coef, dtype=float)
        intercept = np.asarray(self.intercept, dtype=float)

        standardized = (matrix - mean) / scale
        logits = standardized @ coef.T + intercept
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict the highest-probability Iris species for each sample row."""
        probabilities = self.predict_proba(features)
        indices = np.argmax(probabilities, axis=1)
        return np.array([self.classes[int(idx)] for idx in indices], dtype=object)

    def to_dict(self) -> dict[str, Any]:
        """Serialize learned model parameters into a JSON-compatible dictionary."""
        return {
            "model_type": "StandardScaler+LogisticRegression",
            "feature_columns": list(FEATURE_COLUMNS),
            "classes": list(self.classes),
            "scaler_mean": list(self.scaler_mean),
            "scaler_scale": list(self.scaler_scale),
            "coef": [list(row) for row in self.coef],
            "intercept": list(self.intercept),
            "random_state": self.random_state,
            "training_samples": self.training_samples,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PretrainedIrisModel:
        """Reconstruct a PretrainedIrisModel from a serialized JSON dictionary."""
        required_keys = (
            "classes",
            "scaler_mean",
            "scaler_scale",
            "coef",
            "intercept",
        )
        missing = [key for key in required_keys if key not in payload]
        if missing:
            raise ValueError(
                f"Model parameter file missing required key(s): {', '.join(missing)}"
            )

        return cls(
            classes=tuple(str(item) for item in payload["classes"]),
            scaler_mean=tuple(float(val) for val in payload["scaler_mean"]),
            scaler_scale=tuple(float(val) for val in payload["scaler_scale"]),
            coef=tuple(tuple(float(val) for val in row) for row in payload["coef"]),
            intercept=tuple(float(val) for val in payload["intercept"]),
            random_state=int(payload.get("random_state", RANDOM_STATE)),
            training_samples=int(payload.get("training_samples", 120)),
        )


def load_iris_dataset() -> pd.DataFrame:
    """Load the 150-sample scikit-learn Iris dataset with standardized column names."""
    bunch = load_iris(as_frame=True)
    features_df = bunch.data.rename(columns=_RAW_COLUMN_MAPPING).copy()
    species_names = [str(bunch.target_names[idx]) for idx in bunch.target]
    features_df[TARGET_COLUMN] = species_names
    return features_df


def load_iris_splits(
    random_state: int = RANDOM_STATE,
    test_size: int = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the Iris dataset into stratified training (120) and testing (30) sets."""
    dataset = load_iris_dataset()
    train_df, test_df = train_test_split(
        dataset,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset[TARGET_COLUMN],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def validate_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that input data has all required numeric Iris feature columns.

    Raises:
        ValueError: If the DataFrame is empty, misses required columns, or contains
            non-numeric, missing, or non-finite values in any feature column.
    """
    if df.empty:
        raise ValueError("Input CSV is empty; expected at least one sample row.")

    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_columns:
        missing_str = ", ".join(missing_columns)
        raise ValueError(f"Missing required feature column(s): {missing_str}")

    validated = pd.DataFrame(index=df.index)
    invalid_columns: list[str] = []

    for col in FEATURE_COLUMNS:
        series = df[col]
        if series.isna().any():
            invalid_columns.append(f"{col} (contains missing values)")
            continue

        numeric_series = pd.to_numeric(series, errors="coerce")
        if numeric_series.isna().any():
            invalid_columns.append(f"{col} (contains non-numeric values)")
            continue

        values = numeric_series.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            invalid_columns.append(f"{col} (contains non-finite values)")
            continue

        validated[col] = values

    if invalid_columns:
        details = "; ".join(invalid_columns)
        raise ValueError(f"Invalid feature values detected: {details}")

    return validated


def train_model(
    train_df: pd.DataFrame | None = None,
    random_state: int = RANDOM_STATE,
) -> PretrainedIrisModel:
    """Train a StandardScaler + LogisticRegression model on the Iris training split."""
    if train_df is None:
        train_df, _ = load_iris_splits(random_state=random_state)

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}' in training data.")

    features = validate_input_dataframe(train_df)
    target = train_df[TARGET_COLUMN]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features.to_numpy(dtype=float))

    classifier = LogisticRegression(max_iter=200, random_state=random_state)
    classifier.fit(scaled_features, target)

    return PretrainedIrisModel(
        classes=tuple(str(cls) for cls in classifier.classes_),
        scaler_mean=tuple(float(val) for val in scaler.mean_),
        scaler_scale=tuple(float(val) for val in scaler.scale_),
        coef=tuple(tuple(float(val) for val in row) for row in classifier.coef_),
        intercept=tuple(float(val) for val in classifier.intercept_),
        random_state=random_state,
        training_samples=len(features),
    )


def save_model_parameters(
    model: PretrainedIrisModel,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Persist trained model parameters to a JSON file."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(
        json.dumps(model.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return model_path


def load_model_parameters(
    model_path: Path = DEFAULT_MODEL_PATH,
) -> PretrainedIrisModel:
    """Load pre-trained model parameters from a JSON file."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Pretrained model file not found at '{model_path}'. "
            "Run 'python scripts/train_model.py' to generate it."
        )
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    return PretrainedIrisModel.from_dict(payload)


@lru_cache(maxsize=1)
def get_trained_model() -> PretrainedIrisModel:
    """Return the cached pre-trained classifier loaded from saved parameters."""
    return load_model_parameters(DEFAULT_MODEL_PATH)


def predict_dataframe(
    df: pd.DataFrame,
    model: PretrainedIrisModel | None = None,
) -> list[dict[str, Any]]:
    """Validate feature rows and predict Iris species and probabilities."""
    features = validate_input_dataframe(df)
    classifier = model if model is not None else get_trained_model()

    predicted_labels = classifier.predict(features)
    probabilities = classifier.predict_proba(features)
    classes = [str(cls) for cls in classifier.classes_]

    results: list[dict[str, Any]] = []
    for row_idx, (_, row) in enumerate(features.iterrows()):
        row_probs = probabilities[row_idx]
        prob_map = {cls: round(float(prob), 4) for cls, prob in zip(classes, row_probs)}
        results.append(
            {
                "row_index": row_idx,
                "sepal_length": float(row["sepal_length"]),
                "sepal_width": float(row["sepal_width"]),
                "petal_length": float(row["petal_length"]),
                "petal_width": float(row["petal_width"]),
                "predicted_species": str(predicted_labels[row_idx]),
                "confidence": round(float(np.max(row_probs)), 4),
                "probabilities": prob_map,
            }
        )
    return results


def predict_csv(
    source: str | Path | IO[bytes] | IO[str],
    model: PretrainedIrisModel | None = None,
) -> list[dict[str, Any]]:
    """Read an Iris CSV file or stream, validate it, and return predictions."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Input CSV file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to parse CSV content: {exc}") from exc

    return predict_dataframe(df, model=model)


def evaluate_model(
    test_df: pd.DataFrame | None = None,
    model: PretrainedIrisModel | None = None,
) -> float:
    """Evaluate classification accuracy on a labeled Iris DataFrame."""
    if test_df is None:
        _, test_df = load_iris_splits()

    if TARGET_COLUMN not in test_df.columns:
        raise ValueError(f"Missing target column '{TARGET_COLUMN}' in evaluation data.")

    predictions = predict_dataframe(test_df, model=model)
    y_pred = [item["predicted_species"] for item in predictions]
    return float(accuracy_score(test_df[TARGET_COLUMN], y_pred))
