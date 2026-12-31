import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import mlflow
import pandas as pd
from promotion import TRAIN_START, bootstrap_gain, comparison_problems, gate_decision, windows
from mlflow import MlflowClient

from data_checks import run_checks_window
from db import load_env
from features import FEATURES, TARGET, load_labeled
from promotion import TRAIN_START, comparison_problems, gate_decision, windows
from train import SKOPS_TRUSTED, evaluate, fingerprint, git_commit, logistic_model

MODEL_NAME = "late-delivery-model"
ROOT = pathlib.Path(__file__).resolve().parent.parent


def _run_dir(as_of):
    path = ROOT / "runs" / str(as_of)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(as_of, name, data):
    (_run_dir(as_of) / name).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load(as_of, name):
    return json.loads((_run_dir(as_of) / name).read_text(encoding="utf-8"))


def _client():
    env = load_env()
    mlflow.set_tracking_uri(env.get("MLFLOW_TRACKING_URI", "http://localhost:5050"))
    mlflow.set_experiment("late-delivery")
    return MlflowClient()


def _part(df, start, end):
    return df[(df["purchase_date"] >= start) & (df["purchase_date"] < end)]


def check_stage(as_of, force=False):
    client = _client()
    w = windows(as_of)
    df = load_labeled()
    train = _part(df, w["train_start"], w["train_end"])
    holdout = _part(df, w["holdout_start"], w["holdout_end"])

    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion_train_end = pd.Timestamp(client.get_run(champion.run_id).data.params["train_end"])
    reference = _part(df, TRAIN_START, champion_train_end)

    checks = run_checks_window(train, holdout, reference)
    problems = checks["problems"] + comparison_problems(champion_train_end, w["holdout_start"])
    result = {"as_of": str(as_of), "windows": {k: str(v.date()) for k, v in w.items()},
              "train_rows": len(train), "holdout_rows": len(holdout),
              "champion_version": champion.version, "champion_train_end": str(champion_train_end.date()),
              "problems": problems, "alerts": [], "late_rate_shift": None, "drift": []}
    if not problems:
        report, shift = checks["drift"]
        result["alerts"] = report[report["status"] == "ALERT"]["feature"].tolist()
        result["late_rate_shift"] = float(shift)
        result["drift"] = report.round(4).to_dict(orient="records")
    result["status"] = "stopped" if problems else "ok"
    result["retrain"] = (not problems) and (bool(result["alerts"]) or force)
    save(as_of, "check.json", result)
    return result


def train_stage(as_of, dry_run=False):
    check = load(as_of, "check.json")
    if not check["retrain"]:
        raise RuntimeError("The check stage did not ask for retraining.")
    client = _client()
    w = windows(as_of)
    df = load_labeled()
    train = _part(df, w["train_start"], w["train_end"])
    holdout = _part(df, w["holdout_start"], w["holdout_end"])

    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    if champion.version != check["champion_version"]:
        raise RuntimeError("The champion changed since the check stage. Run the check stage again.")

    challenger = logistic_model().fit(train[FEATURES], train[TARGET])
    champion_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{champion.version}")

    y = holdout[TARGET]
    champ_scores = champion_model.predict_proba(holdout[FEATURES])[:, 1]
    chall_scores = challenger.predict_proba(holdout[FEATURES])[:, 1]
    champ = {k: float(v) for k, v in evaluate(y, champ_scores).items()}
    chall = {k: float(v) for k, v in evaluate(y, chall_scores).items()}
    gain_ci = bootstrap_gain(y, champ_scores, chall_scores)
    decision = gate_decision(champ, chall, checks_ok=True, gain_ci=gain_ci)

    with mlflow.start_run(run_name=f"retrain as_of={as_of}" + (" (dry run)" if dry_run else "")) as run:
        mlflow.log_params({
            "as_of": as_of, "model_type": "logistic_regression", "train_end": check["windows"]["train_end"],
            "holdout_start": check["windows"]["holdout_start"], "holdout_end": check["windows"]["holdout_end"],
            "train_rows": len(train), "holdout_rows": len(holdout),
            "champion_version": champion.version, "dry_run": dry_run})
        mlflow.set_tags({"git_commit": git_commit(), "train_fingerprint": fingerprint(train),
                         "gate_decision": "promote" if decision["promote"] else "reject",
                         "drift_alerts": ",".join(check["alerts"]) or "none"})
        for key, value in champ.items():
            mlflow.log_metric(f"champion_{key}", value)
        for key, value in chall.items():
            mlflow.log_metric(f"challenger_{key}", value)
        mlflow.log_metric("recall_gain", decision["recall_gain"])
        mlflow.log_metric("roc_auc_change", decision["auc_change"])
        mlflow.log_metric("recall_gain_ci_low", gain_ci[0])
        mlflow.log_metric("recall_gain_ci_high", gain_ci[1])
        mlflow.log_dict({"late_rate_shift": check["late_rate_shift"], "features": check["drift"]}, "drift.json")
        mlflow.log_dict(decision, "gate_decision.json")
        info = None
        if not dry_run:
            info = mlflow.sklearn.log_model(challenger, name="model", registered_model_name=MODEL_NAME,
                                            skops_trusted_types=SKOPS_TRUSTED)

    version = None
    if info is not None:
        version = info.registered_model_version
        client.set_registered_model_alias(MODEL_NAME, "challenger", version)
    result = {"champion_version": champion.version, "challenger_version": version, "run_id": run.info.run_id,
              "champion_metrics": champ, "challenger_metrics": chall, "decision": decision}
    save(as_of, "train.json", result)
    return result


def promote_stage(as_of):
    train = load(as_of, "train.json")
    version = train["challenger_version"]
    if version is None:
        result = {"status": "dry_run", "message": "Dry run: the registry was not changed."}
        save(as_of, "promote.json", result)
        return result

    client = _client()
    promote = train["decision"]["promote"]
    client.set_model_version_tag(MODEL_NAME, version, "gate_decision", "promoted" if promote else "rejected")
    if not promote:
        result = {"status": "kept", "message": f"Version {version} registered as 'challenger'. "
                                               f"The champion stays at version {train['champion_version']}."}
    else:
        current = client.get_model_version_by_alias(MODEL_NAME, "champion").version
        if current == version:
            result = {"status": "already_promoted", "message": f"Version {version} is already the champion."}
        elif current != train["champion_version"]:
            raise RuntimeError("The champion changed after the comparison, so this promotion is stale.")
        else:
            client.set_registered_model_alias(MODEL_NAME, "previous_champion", current)
            client.set_registered_model_alias(MODEL_NAME, "champion", version)
            result = {"status": "promoted", "message": f"Alias 'champion' now points to version {version} "
                                                       f"(previous: version {current})."}
    save(as_of, "promote.json", result)
    return result