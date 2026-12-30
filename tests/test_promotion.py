import pandas as pd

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