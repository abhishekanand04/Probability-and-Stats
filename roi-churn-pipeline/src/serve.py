"""Local online scoring API that mirrors the Vertex AI custom-container contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_config, resolve_path
from src.features import allowed_feature_columns

cfg = load_config()
MODEL_DIR = resolve_path(cfg["serving"]["model_dir"])
app = FastAPI(title="ROI Churn Scorer", version="1.0.0")
_pipeline = None
_metadata: dict[str, Any] | None = None


class PredictRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(..., min_length=1)


def load_artifacts() -> None:
    global _pipeline, _metadata
    model_path = MODEL_DIR / "model.joblib"
    meta_path = MODEL_DIR / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Model artifacts missing under {MODEL_DIR}")
    _pipeline = joblib.load(model_path)
    _metadata = json.loads(meta_path.read_text())


@app.on_event("startup")
def _startup() -> None:
    try:
        load_artifacts()
    except FileNotFoundError:
        # Allow the process to start so /health can report unreadiness.
        pass


@app.get("/health")
def health() -> dict[str, str]:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, list[dict[str, Any]]]:
    if _pipeline is None or _metadata is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    frame = pd.DataFrame(request.instances)
    missing = [col for col in allowed_feature_columns(cfg) if col not in frame.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing features: {missing}")
    scores = _pipeline.predict_proba(frame[allowed_feature_columns(cfg)])[:, 1]
    threshold = float(_metadata["threshold"])
    predictions = []
    for score in scores:
        probability = float(score)
        predictions.append(
            {
                "churn_probability": round(probability, 6),
                "retain_action": int(probability >= threshold),
                "threshold": threshold,
                "model_name": _metadata["model_name"],
            }
        )
    return {"predictions": predictions}


def main() -> None:
    import uvicorn

    load_artifacts()
    uvicorn.run(
        "src.serve:app",
        host=cfg["serving"]["local_host"],
        port=int(cfg["serving"]["local_port"]),
        reload=False,
    )


if __name__ == "__main__":
    main()
