import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import mlflow
from mlflow import MlflowClient

from db import load_env
from features import FEATURES, TARGET, TRAIN_END, VALID_END, load_labeled, split
from train import SKOPS_TRUSTED, evaluate, fingerprint, git_commit, logistic_model

MODEL_NAME = "late-delivery-model"


def main():
    env = load_env()
    mlflow.set_tracking_uri(env.get("MLFLOW_TRACKING_URI", "http://localhost:5050"))
    mlflow.set_experiment("late-delivery")

    train, valid, _ = split(load_labeled())
    model = logistic_model().fit(train[FEATURES], train[TARGET])
    metrics = evaluate(valid[TARGET], model.predict_proba(valid[FEATURES])[:, 1])

    with mlflow.start_run(run_name="champion v1: logistic regression trained on 2017"):
        mlflow.log_params({"model_type": "logistic_regression", "train_end": TRAIN_END,
                           "valid_end": VALID_END, "train_rows": len(train)})
        mlflow.set_tags({"git_commit": git_commit(), "train_fingerprint": fingerprint(train),
                         "role": "champion_v1"})
        for key, value in metrics.items():
            mlflow.log_metric(f"validation_{key}", float(value))
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                        skops_trusted_types=SKOPS_TRUSTED)

    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"Registered {MODEL_NAME} version {version} and set alias 'champion'.")


if __name__ == "__main__":
    main()