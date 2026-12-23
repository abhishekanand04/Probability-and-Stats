import numpy as np

from src.roi import breakeven_probability, evaluate_policy, tune_threshold


def test_do_nothing_has_zero_savings_when_nobody_is_contacted():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.1, 0.1, 0.1, 0.1])
    result = evaluate_policy(y, scores, 0.99, ltv_loss=1800, offer_cost=120, save_rate=0.35)
    assert result.contacted == 0
    assert result.net_savings_usd == 0
    assert result.do_nothing_loss_usd == 3600


def test_perfect_policy_beats_do_nothing():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.1, 0.2])
    result = evaluate_policy(y, scores, 0.5, ltv_loss=1800, offer_cost=120, save_rate=0.35)
    # Two TPs: each costs 120 + 0.65*1800 = 1290, vs 1800 if ignored. Savings = 2*(1800-1290)=1020
    assert result.tp == 2
    assert result.fp == 0
    assert result.net_savings_usd == 1020


def test_threshold_tuning_prefers_positive_roi():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, size=400)
    scores = np.clip(y * 0.55 + rng.normal(0.2, 0.15, size=400), 0, 1)
    cfg = {
        "ltv_loss_usd": 1800,
        "offer_cost_usd": 120,
        "save_rate": 0.35,
        "threshold_grid_start": 0.05,
        "threshold_grid_end": 0.95,
        "threshold_grid_step": 0.05,
    }
    best, curve = tune_threshold(y, scores, cfg)
    assert best.net_savings_usd >= 0
    assert best.net_savings_usd == curve["net_savings_usd"].max()


def test_breakeven_matches_cost_matrix():
    cfg = {"ltv_loss_usd": 1800, "offer_cost_usd": 120, "save_rate": 0.35}
    assert abs(breakeven_probability(cfg) - (120 / (0.35 * 1800))) < 1e-9
