"""FastAPI service exposing Iris classification predictions."""

from __future__ import annotations

import io
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from example import __version__
from example.demo_module import predict_csv

app = FastAPI(
    title="Iris Classification Prediction API",
    description="3R Course Final Project Backend for Iris species classification.",
    version=__version__,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and readiness check endpoint."""
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, list[dict[str, Any]]]:
    """Predict Iris species and probabilities for an uploaded CSV file."""
    content = await file.read()
    try:
        predictions = predict_csv(io.BytesIO(content))
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=f"{file.filename}: {error}",
        ) from error

    return {"predictions": predictions}
