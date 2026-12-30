import pandas as pd

TRAIN_START = pd.Timestamp("2017-01-01")
MIN_RECALL_GAIN = 0.01
MAX_AUC_DROP = 0.005


def windows(as_of, label_lag_days=30, holdout_months=2):
    """Which months are usable, given that labels arrive late.
    Orders bought in the last 30 days may not be delivered yet, so their
    labels are not known. The usable data ends at the start of that month."""
    as_of = pd.Timestamp(as_of)
    usable_end = (as_of - pd.Timedelta(days=label_lag_days)).to_period("M").to_timestamp()
    holdout_start = usable_end - pd.DateOffset(months=holdout_months)
    return {"train_start": TRAIN_START, "train_end": holdout_start,
            "holdout_start": holdout_start, "holdout_end": usable_end}


def comparison_problems(champion_train_end, holdout_start):
    if pd.Timestamp(champion_train_end) > pd.Timestamp(holdout_start):
        return ["the champion was trained on part of the holdout, so the comparison would be unfair"]
    return []


def gate_decision(champion, challenger, checks_ok=True,
                  min_gain=MIN_RECALL_GAIN, max_auc_drop=MAX_AUC_DROP):
    gain = challenger["recall_top10"] - champion["recall_top10"]
    auc_change = challenger["roc_auc"] - champion["roc_auc"]
    reasons = []
    if not checks_ok:
        reasons.append("data checks failed")
    if gain < min_gain - 1e-9:
        reasons.append(f"top-10% recall gain {gain:+.3f} is below the required {min_gain:+.3f}")
    if auc_change < -max_auc_drop - 1e-9:
        reasons.append(f"ROC-AUC fell by {-auc_change:.3f}, more than the allowed {max_auc_drop:.3f}")
    promote = not reasons
    return {"promote": promote, "recall_gain": gain, "auc_change": auc_change,
            "reasons": reasons or [f"gate passed: recall gain {gain:+.3f}, ROC-AUC change {auc_change:+.3f}"]}