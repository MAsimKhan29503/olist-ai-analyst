import sys

import numpy as np
import pandas as pd

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_labeled, split

FORBIDDEN = {"delivered_at", "days_to_deliver", "avg_review_score", "shipped_at",
             "approved_at", "is_delivered_late"}
MIN_TRAIN_ROWS = 10_000
MAX_NULL_RATE = 0.01
LABEL_RATE_RANGE = (0.005, 0.40)
LABEL_SHIFT_WARN = 0.05
PSI_WARN, PSI_ALERT = 0.10, 0.25

RANGES = {
    "promised_days": (0, 365), "purchase_dow": (0, 6), "purchase_hour": (0, 23),
    "items_count": (1, 200), "items_value_brl": (0, None), "freight_value_brl": (0, None),
    "total_weight_g": (0, None), "total_volume_cm3": (0, None), "n_sellers": (1, 50),
}


def forbidden_features(features):
    return sorted(set(features) & FORBIDDEN)


def quality_failures(df, min_rows=MIN_TRAIN_ROWS):
    problems = []
    if len(df) < min_rows:
        problems.append(f"too few rows: {len(df)} (minimum {min_rows})")
    duplicates = int(df["order_id"].duplicated().sum())
    if duplicates:
        problems.append(f"{duplicates} duplicate order_id rows")
    for col in FEATURES:
        rate = df[col].isna().mean()
        if rate > MAX_NULL_RATE:
            problems.append(f"{col}: {rate:.1%} missing (limit {MAX_NULL_RATE:.0%})")
    for col, (lo, hi) in RANGES.items():
        values = df[col].dropna()
        bad = 0
        if lo is not None:
            bad += int((values < lo).sum())
        if hi is not None:
            bad += int((values > hi).sum())
        if bad:
            problems.append(f"{col}: {bad} values outside the expected range")
    labels = set(df[TARGET].dropna().unique())
    if not labels <= {0, 1}:
        problems.append(f"label has unexpected values: {sorted(labels)}")
    else:
        rate = df[TARGET].mean()
        if not LABEL_RATE_RANGE[0] <= rate <= LABEL_RATE_RANGE[1]:
            problems.append(f"late rate {rate:.1%} is outside the plausible range")
    return problems


def split_problems(train, valid, test):
    problems = []
    for name, part in (("train", train), ("validation", valid), ("test", test)):
        if len(part) == 0:
            problems.append(f"{name} split is empty")
    if len(train) and len(valid) and train["purchase_date"].max() >= valid["purchase_date"].min():
        problems.append("train and validation periods overlap")
    if len(valid) and len(test) and valid["purchase_date"].max() >= test["purchase_date"].min():
        problems.append("validation and test periods overlap")
    return problems


def _psi(p, q, eps=1e-4):
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref, cur):
    cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()), key=str)
    p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(p, q)


def psi_numeric(ref, cur, bins=10):
    ref_values = ref.dropna().to_numpy(dtype=float)
    cur_values = cur.dropna().to_numpy(dtype=float)
    if len(np.unique(ref_values)) <= 20:
        return psi_categorical(pd.Series(ref_values), pd.Series(cur_values))
    inner = np.unique(np.quantile(ref_values, np.linspace(0, 1, bins + 1))[1:-1])
    p = np.bincount(np.searchsorted(inner, ref_values, side="right"), minlength=len(inner) + 1) / len(ref_values)
    q = np.bincount(np.searchsorted(inner, cur_values, side="right"), minlength=len(inner) + 1) / len(cur_values)
    return _psi(p, q)


def drift_report(ref, cur):
    rows = [(c, psi_numeric(ref[c], cur[c])) for c in NUMERIC]
    rows += [(c, psi_categorical(ref[c], cur[c])) for c in CATEGORICAL]
    report = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    report["status"] = np.where(report["psi"] >= PSI_ALERT, "ALERT",
                                np.where(report["psi"] >= PSI_WARN, "warn", "ok"))
    label_shift = float(cur[TARGET].mean() - ref[TARGET].mean())
    return report.reset_index(drop=True), label_shift


def run_checks(train, valid, test, features=FEATURES):
    problems = [f"forbidden feature in use: {f}" for f in forbidden_features(features)]
    problems += split_problems(train, valid, test)
    problems += quality_failures(train)
    drift = {name: drift_report(train, part)
             for name, part in (("validation", valid), ("test", test)) if len(part)}
    return {"problems": problems, "drift": drift}


def run_checks_window(train, holdout, reference=None, features=FEATURES):
    problems = [f"forbidden feature in use: {f}" for f in forbidden_features(features)]
    if len(holdout) == 0:
        problems.append("holdout window is empty")
    elif len(train) and train["purchase_date"].max() >= holdout["purchase_date"].min():
        problems.append("train and holdout periods overlap")
    problems += quality_failures(train)
    drift = None
    if len(holdout):
        drift = drift_report(train if reference is None else reference, holdout)
    return {"problems": problems, "drift": drift}


def main():
    df = load_labeled()
    train, valid, test = split(df)
    result = run_checks(train, valid, test)

    print("== Data quality and guards ==")
    if result["problems"]:
        for p in result["problems"]:
            print("FAIL:", p)
    else:
        print("PASS: all quality checks and guards passed")

    for name, (report, shift) in result["drift"].items():
        print(f"\n== Drift: training data vs {name} ==")
        print(report.round(3).to_string(index=False))
        flag = "  <- ALERT" if abs(shift) >= LABEL_SHIFT_WARN else ""
        print(f"late-rate shift: {shift:+.1%}{flag}")

    sys.exit(1 if result["problems"] else 0)


if __name__ == "__main__":
    main()