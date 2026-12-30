import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_labeled, split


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


def main():
    show_test = "--test" in sys.argv
    df = load_labeled()
    train, valid, test = split(df)
    print(f"train {len(train)} rows ({train[TARGET].mean():.1%} late) | "
          f"validation {len(valid)} ({valid[TARGET].mean():.1%}) | test {len(test)} ({test[TARGET].mean():.1%})\n")

    models = {"logistic regression": logistic_model(), "gradient boosting": boosted_model()}
    for model in models.values():
        model.fit(train[FEATURES], train[TARGET])

    parts = [("validation", valid)] + ([("test", test)] if show_test else [])
    for name, part in parts:
        y = part[TARGET]
        rows = {
            "chance / never late": chance(y),
            "rule: short promise = risky": evaluate(y, -part["promised_days"]),
        }
        for label, model in models.items():
            rows[label] = evaluate(y, model.predict_proba(part[FEATURES])[:, 1])
        table = pd.DataFrame(rows).T[["base_rate", "roc_auc", "pr_auc", "lift", "precision_top10", "recall_top10"]]
        print(f"== {name} ==")
        print(table.round(3).to_string())
        print()
    if not show_test:
        print("(test period not shown. Run with --test once, when you are done tuning.)")


if __name__ == "__main__":
    main()