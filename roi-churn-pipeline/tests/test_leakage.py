import pandas as pd

from src.config import load_config
from src.generate_data import assign_temporal_split, generate_snapshots
from src.leakage_audit import audit_frame, training_view


def _sample_frame():
    cfg = load_config()
    frame = generate_snapshots(400, 7, "2025-01-01", "2025-12-01")
    return cfg, assign_temporal_split(frame, cfg["data"]["train_end"], cfg["data"]["val_end"])


def test_raw_extract_fails_leakage_audit():
    cfg, frame = _sample_frame()
    report = audit_frame(frame, cfg)
    assert report["gate"] == "FAIL"
    assert "L1_PLANTED_POST_OUTCOME" in report["failed_checks"]


def test_training_view_passes_leakage_audit():
    cfg, frame = _sample_frame()
    clean = training_view(frame, cfg)
    report = audit_frame(clean, cfg)
    assert report["gate"] == "PASS", report["failed_checks"]
    for col in cfg["leakage_columns"]:
        assert col not in clean.columns


def test_temporal_split_has_no_customer_overlap():
    cfg, frame = _sample_frame()
    overlap = frame.groupby("customer_id")["split"].nunique().max()
    assert overlap == 1
    times = pd.to_datetime(frame["snapshot_date"])
    assert times[frame["split"] == "train"].max() < times[frame["split"] == "val"].min()
    assert times[frame["split"] == "val"].max() < times[frame["split"] == "test"].min()
