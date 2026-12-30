import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import mlflow
import pandas as pd
from mlflow import MlflowClient

from data_checks import run_checks_window
from db import load_env
from features import FEATURES, TARGET, load_labeled
from promotion import TRAIN_START, comparison_problems, gate_decision, windows
from train import SKOPS_TRUSTED, evaluate, fingerprint, git_commit, logistic_model

MODEL_NAME = "late-delivery-model"


def part(df, start, end):
    return df[(df["purchase_date"] >= start) & (df["purchase_date"] < end)]


def run_cycle(as_of, force=False, dry_run=False):
    env = load_env()
    mlflow.set_tracking_uri(env.get("MLFLOW_TRACKING_URI", "http://localhost:5050"))
    mlflow.set_experiment("late-delivery")
    client = MlflowClient()

    w = windows(as_of)
    df = load_labeled()
    train = part(df, w["train_start"], w["train_end"])
    holdout = part(df, w["holdout_start"], w["holdout_end"])

    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion_train_end = pd.Timestamp(client.get_run(champion.run_id).data.params["train_end"])
    reference = part(df, TRAIN_START, champion_train_end)

    print(f"as_of {as_of}")
    print(f"  train   {w['train_start'].date()} to {w['train_end'].date()}  ({len(train)} rows)")
    print(f"  holdout {w['holdout_start'].date()} to {w['holdout_end'].date()}  ({len(holdout)} rows)")
    print(f"  champion: version {champion.version}, trained before {champion_train_end.date()}")

    checks = run_checks_window(train, holdout, reference)
    problems = checks["problems"] + comparison_problems(champion_train_end, w["holdout_start"])
    if problems:
        print("STOPPED. The checks failed:")
        for p in problems:
            print("  -", p)
        return {"status": "stopped", "problems": problems}

    report, label_shift = checks["drift"]
    alerts = report[report["status"] == "ALERT"]["feature"].tolist()
    print(f"  drift vs the champion's training data: alerts {alerts or 'none'}, late-rate shift {label_shift:+.1%}")
    if not alerts and not force:
        print("SKIPPED. No feature drift alert, so no retraining (use --force to train anyway).")
        return {"status": "skipped"}

    challenger = logistic_model().fit(train[FEATURES], train[TARGET])
    champion_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    y = holdout[TARGET]
    champ_metrics = evaluate(y, champion_model.predict_proba(holdout[FEATURES])[:, 1])
    chall_metrics = evaluate(y, challenger.predict_proba(holdout[FEATURES])[:, 1])
    decision = gate_decision(champ_metrics, chall_metrics, checks_ok=True)

    run_name = f"retrain as_of={as_of}" + (" (dry run)" if dry_run else "")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "as_of": as_of, "model_type": "logistic_regression",
            "train_end": str(w["train_end"].date()), "holdout_start": str(w["holdout_start"].date()),
            "holdout_end": str(w["holdout_end"].date()), "train_rows": len(train),
            "holdout_rows": len(holdout), "champion_version": champion.version,
            "forced": force, "dry_run": dry_run})
        mlflow.set_tags({"git_commit": git_commit(), "train_fingerprint": fingerprint(train),
                         "gate_decision": "promote" if decision["promote"] else "reject",
                         "drift_alerts": ",".join(alerts) or "none"})
        for key, value in champ_metrics.items():
            mlflow.log_metric(f"champion_{key}", float(value))
        for key, value in chall_metrics.items():
            mlflow.log_metric(f"challenger_{key}", float(value))
        mlflow.log_metric("recall_gain", float(decision["recall_gain"]))
        mlflow.log_metric("roc_auc_change", float(decision["auc_change"]))
        mlflow.log_dict({"reference": f"before {champion_train_end.date()}", "late_rate_shift": float(label_shift),
                         "features": report.round(4).to_dict(orient="records")}, "drift.json")
        mlflow.log_dict(decision, "gate_decision.json")
        info = None
        if not dry_run:
            info = mlflow.sklearn.log_model(challenger, name="model", registered_model_name=MODEL_NAME,
                                            skops_trusted_types=SKOPS_TRUSTED)

    table = pd.DataFrame({"champion": champ_metrics, "challenger": chall_metrics}).round(3)
    print("\n" + table.to_string())
    print("\nGATE:", "PROMOTE" if decision["promote"] else "REJECT", "-", "; ".join(decision["reasons"]))

    if not dry_run:
        version = info.registered_model_version
        client.set_registered_model_alias(MODEL_NAME, "challenger", version)
        client.set_model_version_tag(MODEL_NAME, version, "gate_decision",
                                     "promoted" if decision["promote"] else "rejected")
        if decision["promote"]:
            client.set_registered_model_alias(MODEL_NAME, "previous_champion", champion.version)
            client.set_registered_model_alias(MODEL_NAME, "champion", version)
            print(f"Alias 'champion' now points to version {version} (previous: version {champion.version}).")
        else:
            print(f"Version {version} registered as 'challenger'. The champion stays at version {champion.version}.")
    return {"status": "promoted" if decision["promote"] else "rejected", "decision": decision}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", required=True, help="pretend today is this date, e.g. 2018-07-01")
    parser.add_argument("--force", action="store_true", help="train even without a drift alert")
    parser.add_argument("--dry-run", action="store_true", help="log the run but change nothing in the registry")
    args = parser.parse_args()
    run_cycle(args.as_of, force=args.force, dry_run=args.dry_run)