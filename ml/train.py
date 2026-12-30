import hashlib
import subprocess
import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import (CATEGORICAL, FEATURES, NUMERIC, TARGET, TRAIN_END, VALID_END, DATA_END,
                      load_labeled, split)
from db import load_env

SKOPS_TRUSTED = [
    "numpy.dtype",
    "functools.partial",
    "sklearn.utils.validation.check_array",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def evaluate(y, score):
    y, score = np.asarray(y), np.asarray(score)
    base = y.mean()
    top = int(len(y) * 0.10)
    idx = np.argsort(-score)[:top]
    pr = average_precision_score(y, score)
    return {"base_rate": base, "roc_auc": roc_auc_score(y, score), "pr_auc": pr, "lift": pr / base,
            "precision_top10": y[idx].mean(), "recall_top10": y[idx].sum() / y.sum()}


def chance(y):
    base = float(np.mean(y))
    return {"base_rate": base, "roc_auc": 0.5, "pr_auc": base, "lift": 1.0,
            "precision_top10": base, "recall_top10": 0.10}


def logistic_model():
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])


def boosted_model():
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), CATEGORICAL),
    ])
    clf = HistGradientBoostingClassifier(
        categorical_features=[False] * len(NUMERIC) + [True] * len(CATEGORICAL),
        learning_rate=0.05, max_iter=200, random_state=42)
    return Pipeline([("prep", prep), ("clf", clf)])


def fingerprint(df):
    return hashlib.md5("".join(df["order_id"]).encode()).hexdigest()[:12]


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def log_run(name, params, results, model, tags):
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        for split_name, metrics in results.items():
            for key, value in metrics.items():
                mlflow.log_metric(f"{split_name}_{key}", float(value))
        if model is not None:
                mlflow.sklearn.log_model(model, name="model", skops_trusted_types=SKOPS_TRUSTED)


def main():
    show_test = "--test" in sys.argv
    env = load_env()
    mlflow.set_tracking_uri(env.get("MLFLOW_TRACKING_URI", "http://localhost:5050"))
    try:
        mlflow.set_experiment("late-delivery")
    except Exception as e:
        sys.exit(f"Cannot reach MLflow at {mlflow.get_tracking_uri()}. "
                 f"Start it with: docker compose up -d mlflow\n({type(e).__name__})")

    df = load_labeled()
    train, valid, test = split(df)
    print(f"train {len(train)} rows ({train[TARGET].mean():.1%} late) | "
          f"validation {len(valid)} ({valid[TARGET].mean():.1%}) | test {len(test)} ({test[TARGET].mean():.1%})\n")

    base_params = {"train_rows": len(train), "valid_rows": len(valid), "train_end": TRAIN_END,
                   "valid_end": VALID_END, "data_end": DATA_END, "split": "time-based by purchase date"}
    tags = {"git_commit": git_commit(), "feature_view": "ml.v_late_delivery_features",
            "train_fingerprint": fingerprint(train), "features": ",".join(FEATURES),
            "test_evaluated": str(show_test)}

    parts = [("validation", valid)] + ([("test", test)] if show_test else [])
    models = {
        "logistic regression": (logistic_model(), {"model_type": "logistic_regression", "max_iter": 1000}),
        "gradient boosting": (boosted_model(), {"model_type": "hist_gradient_boosting",
                                                "learning_rate": 0.05, "max_iter": 200}),
    }
    for model, _ in models.values():
        model.fit(train[FEATURES], train[TARGET])

    all_results = {}
    rule_results = {name: evaluate(part[TARGET], -part["promised_days"]) for name, part in parts}
    all_results["rule: short promise = risky"] = rule_results
    log_run("rule: short promise = risky", {**base_params, "model_type": "rule"}, rule_results, None, tags)

    for label, (model, params) in models.items():
        results = {name: evaluate(part[TARGET], model.predict_proba(part[FEATURES])[:, 1]) for name, part in parts}
        all_results[label] = results
        log_run(label, {**base_params, **params}, results, model, tags)

    for name, part in parts:
        rows = {"chance / never late": chance(part[TARGET])}
        rows.update({label: res[name] for label, res in all_results.items()})
        table = pd.DataFrame(rows).T[["base_rate", "roc_auc", "pr_auc", "lift", "precision_top10", "recall_top10"]]
        print(f"== {name} ==")
        print(table.round(3).to_string())
        print()
    if not show_test:
        print("(test period not shown. Run with --test only when you are done tuning.)")
    print(f"Runs logged. Open {mlflow.get_tracking_uri()} to compare them.")


if __name__ == "__main__":
    main()