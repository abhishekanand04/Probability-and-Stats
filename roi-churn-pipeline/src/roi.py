"""Cost-matrix threshold tuning and net dollar savings versus doing nothing."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class PolicyResult:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    contacted: int
    do_nothing_loss_usd: float
    policy_loss_usd: float
    net_savings_usd: float
    savings_per_customer_usd: float


def confusion_counts(y_true: np.ndarray, y_hat: np.ndarray) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    return int(tp), int(fp), int(tn), int(fn)


def evaluate_policy(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    ltv_loss: float,
    offer_cost: float,
    save_rate: float,
) -> PolicyResult:
    y_hat = (scores >= threshold).astype(int)
    tp, fp, tn, fn = confusion_counts(y_true, y_hat)
    n = len(y_true)
    n_churn = int(np.sum(y_true == 1))

    # Doing nothing: every churner is lost, no retention spend.
    do_nothing = n_churn * ltv_loss

    # Contact predicted positives.
    # TP: pay offer_cost; save_rate of them stay, so residual loss is (1-save_rate)*ltv.
    # FP: pay offer_cost on a customer who would have stayed.
    # FN: lose full LTV.
    # TN: zero.
    policy = (
        tp * (offer_cost + (1.0 - save_rate) * ltv_loss)
        + fp * offer_cost
        + fn * ltv_loss
    )
    savings = do_nothing - policy
    precision = float(precision_score(y_true, y_hat, zero_division=0))
    recall = float(recall_score(y_true, y_hat, zero_division=0))
    return PolicyResult(
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        contacted=tp + fp,
        do_nothing_loss_usd=float(do_nothing),
        policy_loss_usd=float(policy),
        net_savings_usd=float(savings),
        savings_per_customer_usd=float(savings / n if n else 0.0),
    )


def tune_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    cfg_roi: dict,
) -> tuple[PolicyResult, pd.DataFrame]:
    grid = np.round(
        np.arange(
            cfg_roi["threshold_grid_start"],
            cfg_roi["threshold_grid_end"] + 1e-9,
            cfg_roi["threshold_grid_step"],
        ),
        4,
    )
    rows = []
    best: PolicyResult | None = None
    for threshold in grid:
        result = evaluate_policy(
            y_true,
            scores,
            float(threshold),
            cfg_roi["ltv_loss_usd"],
            cfg_roi["offer_cost_usd"],
            cfg_roi["save_rate"],
        )
        rows.append(asdict(result))
        if best is None or result.net_savings_usd > best.net_savings_usd:
            best = result
    assert best is not None
    return best, pd.DataFrame(rows)


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def breakeven_probability(cfg_roi: dict) -> float:
    """Minimum churn probability at which contacting a customer has positive expected value.

    Expected savings if we contact:
      p * save_rate * ltv_loss - offer_cost
    Set to zero: p* = offer_cost / (save_rate * ltv_loss)
    """
    denom = cfg_roi["save_rate"] * cfg_roi["ltv_loss_usd"]
    if denom <= 0:
        return 1.0
    return float(cfg_roi["offer_cost_usd"] / denom)
