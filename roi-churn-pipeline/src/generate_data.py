"""Generate a B2B/SaaS-style churn snapshot table with planted leakage columns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path


CONTRACTS = np.array(["month-to-month", "one-year", "two-year"])
PAYMENTS = np.array(["credit_card", "bank_transfer", "mailed_check", "electronic_check"])
INTERNET = np.array(["fiber", "dsl", "none"])
CANCEL_REASONS = np.array(
    ["price", "competitor", "support", "relocation", "product_fit", "unknown"]
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_snapshots(n_customers: int, seed: int, start: str, end: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    snapshot_months = pd.date_range(start, end, freq="MS")
    customer_ids = np.array([f"C{idx:06d}" for idx in range(n_customers)])

    rows: list[dict] = []
    for snapshot in snapshot_months:
        n = n_customers
        tenure = rng.integers(1, 72, size=n)
        contract = rng.choice(CONTRACTS, size=n, p=[0.55, 0.25, 0.20])
        payment = rng.choice(PAYMENTS, size=n, p=[0.35, 0.25, 0.15, 0.25])
        internet = rng.choice(INTERNET, size=n, p=[0.45, 0.40, 0.15])
        monthly = np.round(rng.normal(78, 22, size=n).clip(20, 180), 2)
        products = rng.integers(1, 5, size=n)
        tickets = rng.poisson(1.1, size=n)
        late = rng.poisson(0.35, size=n)
        usage_trend = np.round(rng.normal(-0.02, 0.18, size=n), 3)
        nps = rng.integers(0, 11, size=n)
        days_login = rng.integers(0, 45, size=n)
        usage_gb = np.round(rng.normal(120, 40, size=n).clip(5, 400), 1)
        paperless = rng.integers(0, 2, size=n)
        partner = rng.integers(0, 2, size=n)
        dependents = rng.integers(0, 2, size=n)
        senior = rng.binomial(1, 0.16, size=n)
        competitor = rng.binomial(1, 0.22, size=n)
        total = np.round(monthly * np.maximum(tenure, 1) * rng.uniform(0.85, 1.05, size=n), 2)

        logit = (
            -1.55
            + 1.15 * (contract == "month-to-month")
            - 0.55 * (contract == "two-year")
            - 0.025 * tenure
            + 0.22 * tickets
            + 0.38 * late
            - 1.8 * usage_trend
            - 0.09 * nps
            + 0.012 * (monthly - 78)
            + 0.028 * days_login
            + 0.45 * competitor
            + 0.18 * (payment == "electronic_check")
            + 0.12 * senior
            - 0.15 * partner
        )
        churn_prob = _sigmoid(logit)
        churned = rng.binomial(1, churn_prob)

        # Planted leakage: only populated from post-outcome processes.
        cancellation_reason = np.where(
            churned == 1, rng.choice(CANCEL_REASONS, size=n), "not_applicable"
        )
        exit_survey = np.where(churned == 1, rng.integers(0, 7, size=n), np.nan)
        retention_accepted = np.where(churned == 1, rng.binomial(1, 0.08, size=n), 0)
        days_to_churn = np.where(churned == 1, rng.integers(1, 90, size=n), np.nan)
        account_closed = churned.copy()
        tickets_next_30d = tickets + churned * rng.integers(1, 4, size=n)

        for i in range(n):
            rows.append(
                {
                    "customer_id": customer_ids[i],
                    "snapshot_date": snapshot.strftime("%Y-%m-%d"),
                    "tenure_months": int(tenure[i]),
                    "monthly_charges": float(monthly[i]),
                    "total_charges": float(total[i]),
                    "contract_type": str(contract[i]),
                    "payment_method": str(payment[i]),
                    "internet_service": str(internet[i]),
                    "paperless_billing": int(paperless[i]),
                    "support_tickets_90d": int(tickets[i]),
                    "late_payments_90d": int(late[i]),
                    "usage_trend_90d": float(usage_trend[i]),
                    "nps_score": int(nps[i]),
                    "days_since_last_login": int(days_login[i]),
                    "num_products": int(products[i]),
                    "avg_monthly_usage_gb": float(usage_gb[i]),
                    "has_partner": int(partner[i]),
                    "has_dependents": int(dependents[i]),
                    "senior_flag": int(senior[i]),
                    "competitor_offer_seen": int(competitor[i]),
                    "cancellation_reason": str(cancellation_reason[i]),
                    "exit_survey_score": None if np.isnan(exit_survey[i]) else int(exit_survey[i]),
                    "retention_offer_accepted": int(retention_accepted[i]),
                    "days_to_churn": None if np.isnan(days_to_churn[i]) else int(days_to_churn[i]),
                    "account_closed_flag": int(account_closed[i]),
                    "support_tickets_next_30d": int(tickets_next_30d[i]),
                    "churned_within_90d": int(churned[i]),
                }
            )

    frame = pd.DataFrame(rows)
    # Keep one snapshot per customer so group leakage is a real risk if someone random-splits.
    frame = (
        frame.sample(frac=1.0, random_state=seed)
        .drop_duplicates("customer_id", keep="first")
        .sort_values(["snapshot_date", "customer_id"])
        .reset_index(drop=True)
    )
    return frame


def assign_temporal_split(frame: pd.DataFrame, train_end: str, val_end: str) -> pd.DataFrame:
    out = frame.copy()
    snapshot = pd.to_datetime(out["snapshot_date"])
    out["split"] = np.where(
        snapshot <= pd.Timestamp(train_end),
        "train",
        np.where(snapshot <= pd.Timestamp(val_end), "val", "test"),
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic churn snapshots")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    frame = generate_snapshots(
        n_customers=cfg["data"]["n_customers"],
        seed=cfg["project"]["random_seed"],
        start=cfg["data"]["snapshot_start"],
        end=cfg["data"]["snapshot_end"],
    )
    frame = assign_temporal_split(frame, cfg["data"]["train_end"], cfg["data"]["val_end"])
    out_path = resolve_path(cfg["data"]["raw_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"Wrote {len(frame):,} rows to {out_path}")
    print(frame["split"].value_counts().to_string())
    print(f"Churn rate: {frame['churned_within_90d'].mean():.3f}")


if __name__ == "__main__":
    main()
