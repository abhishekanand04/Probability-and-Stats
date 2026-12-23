"""Score a CSV or BigQuery extract locally, using the same threshold as online serving."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import load_config, resolve_path
from src.features import allowed_feature_columns


def score_frame(frame: pd.DataFrame, model_dir: Path, cfg: dict) -> pd.DataFrame:
    pipeline = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    features = allowed_feature_columns(cfg)
    scores = pipeline.predict_proba(frame[features])[:, 1]
    threshold = float(metadata["threshold"])
    out = frame.copy()
    out["churn_probability"] = scores
    out["retain_action"] = (scores >= threshold).astype(int)
    out["threshold"] = threshold
    out["model_name"] = metadata["model_name"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch score customer snapshots")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    input_path = args.input or resolve_path("data/processed/training_view.csv")
    output_path = args.output or resolve_path(cfg["serving"]["batch_output"])
    frame = pd.read_csv(input_path)
    scored = score_frame(frame, resolve_path(cfg["serving"]["model_dir"]), cfg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)
    action_rate = float(scored["retain_action"].mean())
    print(f"Wrote {len(scored):,} scored rows to {output_path}")
    print(f"Retention contact rate: {action_rate:.3f}")


if __name__ == "__main__":
    main()
