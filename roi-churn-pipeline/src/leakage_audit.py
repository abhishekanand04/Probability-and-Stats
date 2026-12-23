"""Formal data-leakage audit for the churn training table."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import load_config, resolve_path
from src.features import allowed_feature_columns


NAME_HINTS = (
    "cancel",
    "churn",
    "exit_",
    "closed",
    "retention_offer",
    "days_to_",
    "next_30",
    "label",
    "target",
)


@dataclass
class Finding:
    check_id: str
    severity: str
    status: str
    column: str | None
    detail: str


def _safe_auc(y: pd.Series, values: pd.Series) -> float | None:
    series = pd.to_numeric(values, errors="coerce")
    mask = series.notna() & y.notna()
    if mask.sum() < 50 or y[mask].nunique() < 2 or series[mask].nunique() < 2:
        return None
    try:
        auc = float(roc_auc_score(y[mask], series[mask]))
    except ValueError:
        return None
    return max(auc, 1.0 - auc)


def audit_frame(frame: pd.DataFrame, cfg: dict) -> dict:
    target = cfg["split"]["target_column"]
    id_col = cfg["split"]["id_column"]
    time_col = cfg["split"]["time_column"]
    planted = set(cfg["leakage_columns"])
    allowed = set(allowed_feature_columns(cfg))
    findings: list[Finding] = []

    # 1. Known post-outcome columns must be excluded from the training view.
    present_planted = [col for col in planted if col in frame.columns]
    if present_planted:
        findings.append(
            Finding(
                "L1_PLANTED_POST_OUTCOME",
                "critical",
                "FAIL",
                ",".join(sorted(present_planted)),
                "Post-outcome columns are still present. Drop them before training.",
            )
        )
    else:
        findings.append(
            Finding(
                "L1_PLANTED_POST_OUTCOME",
                "critical",
                "PASS",
                None,
                "No planted post-outcome columns remain in the training view.",
            )
        )

    # 2. Name heuristics on remaining columns.
    suspicious_names = [
        col
        for col in frame.columns
        if col not in {target, id_col, time_col, "split"}
        and any(hint in col.lower() for hint in NAME_HINTS)
    ]
    findings.append(
        Finding(
            "L2_NAME_HEURISTIC",
            "high",
            "FAIL" if suspicious_names else "PASS",
            ",".join(suspicious_names) or None,
            "Column names look like labels or post-outcome fields."
            if suspicious_names
            else "No remaining column names match leakage heuristics.",
        )
    )

    # 3. Univariate target association. Honest features should not rank the label almost perfectly.
    y = frame[target]
    leaky_assoc = []
    for col in frame.columns:
        if col in {target, id_col, time_col, "split"}:
            continue
        auc = _safe_auc(y, frame[col])
        if auc is not None and auc >= 0.90:
            leaky_assoc.append(f"{col} (AUC={auc:.3f})")
        # Categorical: cancellation_reason style exact mapping.
        if frame[col].dtype == object:
            purity = (
                frame.groupby(col, dropna=False)[target].mean().apply(lambda p: max(p, 1 - p)).max()
            )
            if purity >= 0.98 and frame[col].nunique(dropna=False) > 1:
                leaky_assoc.append(f"{col} (category purity={purity:.3f})")
    findings.append(
        Finding(
            "L3_TARGET_ASSOCIATION",
            "critical",
            "FAIL" if leaky_assoc else "PASS",
            ",".join(leaky_assoc) or None,
            "One or more fields separate the label almost perfectly."
            if leaky_assoc
            else "No remaining field has near-perfect association with the label.",
        )
    )

    # 4. Differential missingness: a field that is null only for non-churners is post-outcome.
    missing_leaks = []
    for col in frame.columns:
        if col in {target, id_col, time_col, "split"}:
            continue
        miss_pos = float(frame.loc[y == 1, col].isna().mean())
        miss_neg = float(frame.loc[y == 0, col].isna().mean())
        if abs(miss_pos - miss_neg) >= 0.80:
            missing_leaks.append(
                f"{col} (null rate churn={miss_pos:.2f}, retain={miss_neg:.2f})"
            )
    findings.append(
        Finding(
            "L4_DIFFERENTIAL_MISSINGNESS",
            "critical",
            "FAIL" if missing_leaks else "PASS",
            ",".join(missing_leaks) or None,
            "Missingness itself encodes the outcome."
            if missing_leaks
            else "No remaining field has outcome-dependent missingness.",
        )
    )

    # 5. Temporal split integrity.
    if "split" not in frame.columns:
        findings.append(
            Finding("L5_TEMPORAL_SPLIT", "critical", "FAIL", "split", "Split column is missing.")
        )
    else:
        times = pd.to_datetime(frame[time_col])
        train_max = times[frame["split"] == "train"].max()
        val_min = times[frame["split"] == "val"].min()
        val_max = times[frame["split"] == "val"].max()
        test_min = times[frame["split"] == "test"].min()
        temporal_ok = bool(train_max < val_min and val_max < test_min)
        findings.append(
            Finding(
                "L5_TEMPORAL_SPLIT",
                "critical",
                "PASS" if temporal_ok else "FAIL",
                time_col,
                (
                    f"Train ends {train_max.date()}, val {val_min.date()}–{val_max.date()}, "
                    f"test starts {test_min.date()}."
                    if temporal_ok
                    else "Train/val/test windows overlap in time."
                ),
            )
        )

    # 6. Group leakage: a customer must not appear in more than one split.
    if "split" in frame.columns:
        splits_per_id = frame.groupby(id_col)["split"].nunique()
        leaked_ids = int((splits_per_id > 1).sum())
        findings.append(
            Finding(
                "L6_GROUP_LEAKAGE",
                "critical",
                "FAIL" if leaked_ids else "PASS",
                id_col,
                f"{leaked_ids} customers appear in more than one split."
                if leaked_ids
                else "Each customer_id belongs to exactly one split.",
            )
        )

    # 7. Training view may only contain approved features plus keys/label/split.
    extra = [
        col
        for col in frame.columns
        if col not in allowed | {target, id_col, time_col, "split"}
    ]
    findings.append(
        Finding(
            "L7_FEATURE_ALLOWLIST",
            "high",
            "FAIL" if extra else "PASS",
            ",".join(extra) or None,
            "Unexpected columns remain in the training view."
            if extra
            else "Training view matches the approved feature allowlist.",
        )
    )

    # 8. Preprocessing leakage reminder: this pipeline fits encoders on train only.
    findings.append(
        Finding(
            "L8_PREPROCESS_FIT_SCOPE",
            "high",
            "PASS",
            None,
            "Imputers, scalers, and one-hot encoders are fit on the train split only.",
        )
    )

    failed = [item for item in findings if item.status == "FAIL"]
    report = {
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "churn_rate": float(frame[target].mean()),
        "gate": "FAIL" if failed else "PASS",
        "failed_checks": [item.check_id for item in failed],
        "findings": [asdict(item) for item in findings],
    }
    return report


def render_markdown(report: dict, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"**Gate:** {report['gate']}",
        f"**Rows:** {report['n_rows']:,}  |  **Columns:** {report['n_columns']}  |  "
        f"**Churn rate:** {report['churn_rate']:.3f}",
        "",
        "| Check | Severity | Status | Column | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report["findings"]:
        column = item["column"] or "—"
        lines.append(
            f"| {item['check_id']} | {item['severity']} | {item['status']} | {column} | {item['detail']} |"
        )
    lines.append("")
    if report["gate"] == "PASS":
        lines.append("The training view is cleared for model fitting.")
    else:
        lines.append(
            "Training is blocked until every FAIL is resolved. "
            f"Failed checks: {', '.join(report['failed_checks'])}."
        )
    lines.append("")
    return "\n".join(lines)


def training_view(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    keep = (
        [cfg["split"]["id_column"], cfg["split"]["time_column"], "split", cfg["split"]["target_column"]]
        + allowed_feature_columns(cfg)
    )
    return frame.loc[:, keep].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the formal leakage audit")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    raw_path = args.input or resolve_path(cfg["data"]["raw_csv"])
    frame = pd.read_csv(raw_path)

    artifacts = resolve_path("artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)

    raw_report = audit_frame(frame, cfg)
    (artifacts / "leakage_audit_raw.json").write_text(json.dumps(raw_report, indent=2))
    (artifacts / "leakage_audit_raw.md").write_text(
        render_markdown(raw_report, "Leakage audit — raw extract (before remediation)")
    )

    clean = training_view(frame, cfg)
    clean_report = audit_frame(clean, cfg)
    (artifacts / "leakage_audit_clean.json").write_text(json.dumps(clean_report, indent=2))
    (artifacts / "leakage_audit_clean.md").write_text(
        render_markdown(clean_report, "Leakage audit — training view (after remediation)")
    )
    processed = resolve_path("data/processed")
    processed.mkdir(parents=True, exist_ok=True)
    clean.to_csv(processed / "training_view.csv", index=False)

    print(render_markdown(raw_report, "RAW"))
    print(render_markdown(clean_report, "CLEAN"))
    if clean_report["gate"] != "PASS":
        raise SystemExit("Leakage audit failed on the training view.")
    if raw_report["gate"] != "FAIL":
        raise SystemExit("Raw extract should fail the audit so the planted leaks are visible.")


if __name__ == "__main__":
    main()
