"""Train candidate models, tune the ROI threshold, and persist the winner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import load_config, resolve_path
from src.features import build_preprocessor, split_xy
from src.roi import breakeven_probability, ranking_metrics, tune_threshold


def build_estimator(name: str, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=400, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def plot_roi_curve(curve: pd.DataFrame, chosen: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(curve["threshold"], curve["net_savings_usd"], color="#1f4e79", linewidth=2)
    ax.axvline(chosen, color="#b45309", linestyle="--", label=f"Chosen threshold {chosen:.2f}")
    ax.axhline(0, color="#6b7280", linewidth=1)
    ax.set_xlabel("Decision threshold (predicted churn probability)")
    ax.set_ylabel("Net savings vs doing nothing (USD)")
    ax.set_title("Validation net savings by retention threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models and tune the ROI threshold")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = cfg["project"]["random_seed"]

    clean_path = resolve_path("data/processed/training_view.csv")
    frame = pd.read_csv(clean_path)
    x_train, y_train, _ = split_xy(frame, cfg, "train")
    x_val, y_val, _ = split_xy(frame, cfg, "val")
    x_test, y_test, test_rows = split_xy(frame, cfg, "test")

    artifacts = resolve_path("artifacts")
    model_dir = resolve_path(cfg["serving"]["model_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    leaderboard = []
    fitted = {}
    for name in cfg["training"]["models"]:
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(cfg)),
                ("model", build_estimator(name, seed)),
            ]
        )
        pipe.fit(x_train, y_train)
        val_scores = pipe.predict_proba(x_val)[:, 1]
        best_policy, curve = tune_threshold(y_val.to_numpy(), val_scores, cfg["roi"])
        metrics = ranking_metrics(y_val.to_numpy(), val_scores)
        row = {
            "model": name,
            "val_roc_auc": metrics["roc_auc"],
            "val_pr_auc": metrics["pr_auc"],
            "val_threshold": best_policy.threshold,
            "val_net_savings_usd": best_policy.net_savings_usd,
            "val_precision": best_policy.precision,
            "val_recall": best_policy.recall,
        }
        leaderboard.append(row)
        fitted[name] = {"pipeline": pipe, "policy": best_policy, "curve": curve}
        curve.to_csv(artifacts / f"roi_curve_{name}.csv", index=False)

    board = pd.DataFrame(leaderboard).sort_values("val_net_savings_usd", ascending=False)
    board.to_csv(artifacts / "leaderboard.csv", index=False)
    winner_name = str(board.iloc[0]["model"])
    winner = fitted[winner_name]
    pipeline = winner["pipeline"]
    policy = winner["policy"]

    test_scores = pipeline.predict_proba(x_test)[:, 1]
    test_metrics = ranking_metrics(y_test.to_numpy(), test_scores)
    from src.roi import evaluate_policy

    test_policy = evaluate_policy(
        y_test.to_numpy(),
        test_scores,
        policy.threshold,
        cfg["roi"]["ltv_loss_usd"],
        cfg["roi"]["offer_cost_usd"],
        cfg["roi"]["save_rate"],
    )
    default_policy = evaluate_policy(
        y_test.to_numpy(),
        test_scores,
        0.50,
        cfg["roi"]["ltv_loss_usd"],
        cfg["roi"]["offer_cost_usd"],
        cfg["roi"]["save_rate"],
    )
    analytic_threshold = breakeven_probability(cfg["roi"])
    analytic_policy = evaluate_policy(
        y_test.to_numpy(),
        test_scores,
        analytic_threshold,
        cfg["roi"]["ltv_loss_usd"],
        cfg["roi"]["offer_cost_usd"],
        cfg["roi"]["save_rate"],
    )

    plot_roi_curve(winner["curve"], policy.threshold, artifacts / "roi_curve.png")

    joblib.dump(pipeline, model_dir / "model.joblib")
    metadata = {
        "model_name": winner_name,
        "threshold": policy.threshold,
        "analytic_breakeven_threshold": analytic_threshold,
        "roi": cfg["roi"],
        "feature_columns": list(x_train.columns),
        "val_policy": policy.__dict__,
        "test_metrics": test_metrics,
        "test_policy": test_policy.__dict__,
        "test_policy_threshold_0_50": default_policy.__dict__,
        "test_policy_analytic_threshold": analytic_policy.__dict__,
        "leaderboard": board.to_dict(orient="records"),
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "n_test": int(len(x_test)),
        "test_churn_rate": float(y_test.mean()),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (artifacts / "metrics.json").write_text(json.dumps(metadata, indent=2))

    scored = test_rows[[cfg["split"]["id_column"], cfg["split"]["time_column"]]].copy()
    scored["churn_probability"] = test_scores
    scored["retain_action"] = (test_scores >= policy.threshold).astype(int)
    scored["actual_churn"] = y_test.to_numpy()
    scored.to_csv(artifacts / "test_scores.csv", index=False)

    report = _roi_markdown(metadata)
    (artifacts / "roi_report.md").write_text(report)
    print(board.to_string(index=False))
    print()
    print(report)


def _roi_markdown(metadata: dict) -> str:
    test = metadata["test_policy"]
    naive = metadata["test_policy_threshold_0_50"]
    analytic = metadata["test_policy_analytic_threshold"]
    roi = metadata["roi"]
    lines = [
        "# ROI report — held-out test window",
        "",
        f"Selected model: **{metadata['model_name']}**",
        f"Validation-tuned threshold: **{metadata['threshold']:.2f}**",
        f"Analytic break-even probability: **{metadata['analytic_breakeven_threshold']:.3f}**",
        "",
        "## Cost matrix",
        "",
        f"- Lost customer LTV: ${roi['ltv_loss_usd']:,.0f}",
        f"- Retention offer cost: ${roi['offer_cost_usd']:,.0f}",
        f"- Offer save rate on true churners: {roi['save_rate']:.0%}",
        "",
        "Doing nothing loses LTV on every churner and spends $0 on offers.",
        "",
        "## Test-set dollar outcomes",
        "",
        "| Policy | Threshold | Contacted | Precision | Recall | Net savings vs do-nothing |",
        "| --- | --- | --- | --- | --- | --- |",
        (
            f"| Tuned on validation ROI | {test['threshold']:.2f} | {test['contacted']} | "
            f"{test['precision']:.3f} | {test['recall']:.3f} | ${test['net_savings_usd']:,.0f} |"
        ),
        (
            f"| Default 0.50 cutoff | {naive['threshold']:.2f} | {naive['contacted']} | "
            f"{naive['precision']:.3f} | {naive['recall']:.3f} | ${naive['net_savings_usd']:,.0f} |"
        ),
        (
            f"| Analytic break-even | {analytic['threshold']:.2f} | {analytic['contacted']} | "
            f"{analytic['precision']:.3f} | {analytic['recall']:.3f} | ${analytic['net_savings_usd']:,.0f} |"
        ),
        (
            f"| Do nothing | — | 0 | — | — | $0 |"
        ),
        "",
        f"Do-nothing loss on the test window: ${test['do_nothing_loss_usd']:,.0f}.",
        f"Tuned policy residual loss: ${test['policy_loss_usd']:,.0f}.",
        f"Test ROC-AUC: {metadata['test_metrics']['roc_auc']:.3f}; "
        f"PR-AUC: {metadata['test_metrics']['pr_auc']:.3f}.",
        "",
        "The threshold is frozen from validation ROI. A nearby cutoff can win or lose "
        "a few hundred dollars on the later test window; the decision rule is still "
        "the validation-tuned threshold, compared against doing nothing.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
