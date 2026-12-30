import numpy as np
import pandas as pd

import data_checks as dc
from features import FEATURES


def make_df(n=2000, seed=0, start="2017-06-01"):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "order_id": [f"o{seed}_{i}" for i in range(n)],
        "purchase_date": pd.to_datetime(start) + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
        "promised_days": rng.normal(24, 6, n).clip(3, 100),
        "purchase_dow": rng.integers(0, 7, n).astype(float),
        "purchase_hour": rng.integers(0, 24, n).astype(float),
        "items_count": rng.integers(1, 4, n).astype(float),
        "items_value_brl": rng.gamma(2, 60, n),
        "freight_value_brl": rng.gamma(2, 10, n),
        "freight_ratio": rng.uniform(0, 1, n),
        "n_sellers": np.ones(n),
        "total_weight_g": rng.gamma(2, 800, n),
        "total_volume_cm3": rng.gamma(2, 4000, n),
        "same_state": rng.integers(0, 2, n).astype(float),
        "main_category": rng.choice(["a", "b", "c"], n),
        "customer_state": rng.choice(["SP", "RJ", "MG"], n),
        "seller_state": rng.choice(["SP", "RJ"], n),
        "is_late": (rng.random(n) < 0.08).astype(int),
    })


def test_clean_data_passes():
    assert dc.quality_failures(make_df(), min_rows=100) == []


def test_too_few_rows():
    assert any("too few" in p for p in dc.quality_failures(make_df(50), min_rows=100))


def test_duplicates_are_caught():
    df = make_df()
    df = pd.concat([df, df.head(5)])
    assert any("duplicate" in p for p in dc.quality_failures(df, min_rows=100))


def test_missing_values_are_caught():
    df = make_df()
    df.loc[df.index[:100], "promised_days"] = np.nan
    assert any("promised_days" in p and "missing" in p for p in dc.quality_failures(df, min_rows=100))


def test_out_of_range_is_caught():
    df = make_df()
    df.loc[df.index[0], "promised_days"] = -3
    assert any("promised_days" in p and "range" in p for p in dc.quality_failures(df, min_rows=100))


def test_label_must_be_binary():
    df = make_df()
    df.loc[df.index[0], "is_late"] = 2
    assert any("label" in p for p in dc.quality_failures(df, min_rows=100))


def test_forbidden_features_are_detected():
    assert dc.forbidden_features(["promised_days", "days_to_deliver"]) == ["days_to_deliver"]


def test_run_checks_blocks_a_leaky_feature_list():
    train, valid, test = make_df(seed=1, start="2017-01-01"), make_df(seed=2, start="2017-06-01"), make_df(seed=3, start="2017-10-01")
    result = dc.run_checks(train, valid, test, features=FEATURES + ["avg_review_score"])
    assert any("forbidden" in p for p in result["problems"])


def test_overlapping_periods_are_caught():
    a, b, c = make_df(seed=1), make_df(seed=2), make_df(seed=3, start="2018-01-01")
    assert any("overlap" in p for p in dc.split_problems(a, b, c))


def test_psi_is_small_for_the_same_distribution():
    assert dc.psi_numeric(make_df(seed=1)["promised_days"], make_df(seed=2)["promised_days"]) < 0.05


def test_psi_detects_a_numeric_shift():
    shifted = make_df(seed=2)["promised_days"] - 12
    assert dc.psi_numeric(make_df(seed=1)["promised_days"], shifted) > 0.25


def test_psi_detects_a_category_shift():
    ref = pd.Series(["a", "b", "c"] * 100)
    assert dc.psi_categorical(ref, pd.Series(["a"] * 300)) > 0.25


def test_drift_report_flags_the_shifted_feature_and_label():
    cur = make_df(seed=3)
    cur["promised_days"] = cur["promised_days"] - 12
    cur["is_late"] = 1
    report, shift = dc.drift_report(make_df(seed=1), cur)
    assert report.set_index("feature").loc["promised_days", "status"] == "ALERT"
    assert shift > 0.5

def test_window_check_flags_overlap():
    a, b = make_df(seed=1, start="2017-06-01"), make_df(seed=2, start="2017-06-01")
    assert any("overlap" in p for p in dc.run_checks_window(a, b)["problems"])


def test_window_check_flags_an_empty_holdout():
    result = dc.run_checks_window(make_df(seed=1), make_df(seed=2).head(0))
    assert any("empty" in p for p in result["problems"])