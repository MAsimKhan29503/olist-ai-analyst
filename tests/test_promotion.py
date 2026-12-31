import pandas as pd
import numpy as np
import promotion as p

CHAMPION = {"recall_top10": 0.25, "roc_auc": 0.70}


def test_a_clear_winner_is_promoted():
    assert p.gate_decision(CHAMPION, {"recall_top10": 0.27, "roc_auc": 0.71})["promote"]


def test_a_gain_below_the_margin_is_rejected():
    assert not p.gate_decision(CHAMPION, {"recall_top10": 0.255, "roc_auc": 0.71})["promote"]


def test_a_gain_exactly_at_the_margin_passes():
    assert p.gate_decision(CHAMPION, {"recall_top10": 0.26, "roc_auc": 0.70})["promote"]


def test_a_big_auc_drop_is_rejected_even_with_a_recall_gain():
    assert not p.gate_decision(CHAMPION, {"recall_top10": 0.30, "roc_auc": 0.69})["promote"]


def test_a_small_auc_drop_is_tolerated():
    assert p.gate_decision(CHAMPION, {"recall_top10": 0.27, "roc_auc": 0.696})["promote"]


def test_failed_data_checks_block_promotion():
    result = p.gate_decision(CHAMPION, {"recall_top10": 0.40, "roc_auc": 0.80}, checks_ok=False)
    assert not result["promote"] and "data checks failed" in result["reasons"]


def test_an_identical_model_is_never_promoted():
    assert not p.gate_decision(CHAMPION, dict(CHAMPION))["promote"]


def test_windows_for_july():
    w = p.windows("2018-07-01")
    assert w["holdout_start"] == pd.Timestamp("2018-04-01")
    assert w["holdout_end"] == pd.Timestamp("2018-06-01")
    assert w["train_end"] == w["holdout_start"]


def test_label_lag_rounds_down_to_a_month_start():
    assert p.windows("2018-07-15")["holdout_end"] == pd.Timestamp("2018-06-01")


def test_april_first_gives_the_same_training_end_as_the_first_champion():
    w = p.windows("2018-04-01")
    assert w["train_end"] == pd.Timestamp("2018-01-01")


def test_a_champion_trained_into_the_holdout_is_flagged():
    assert p.comparison_problems("2018-05-01", "2018-04-01")
    assert p.comparison_problems("2018-04-01", "2018-04-01") == []

def _labels(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return rng, (rng.random(n) < 0.10).astype(int)


def test_bootstrap_of_identical_scores_is_exactly_zero():
    rng, y = _labels()
    s = rng.random(len(y))
    assert p.bootstrap_gain(y, s, s, n=100) == (0.0, 0.0)


def test_bootstrap_sees_a_clearly_better_model():
    rng, y = _labels()
    weak, strong = rng.random(len(y)), y + rng.random(len(y))
    low, high = p.bootstrap_gain(y, weak, strong, n=100)
    assert low > 0.3


def test_bootstrap_interval_has_a_width_for_different_models():
    rng, y = _labels()
    low, high = p.bootstrap_gain(y, rng.random(len(y)), rng.random(len(y)), n=100)
    assert high > low


def test_gate_rejects_a_gain_whose_interval_includes_zero():
    challenger = {"recall_top10": 0.27, "roc_auc": 0.71}
    assert not p.gate_decision(CHAMPION, challenger, gain_ci=(-0.004, 0.04))["promote"]


def test_gate_accepts_a_clear_gain():
    challenger = {"recall_top10": 0.27, "roc_auc": 0.71}
    assert p.gate_decision(CHAMPION, challenger, gain_ci=(0.005, 0.035))["promote"]