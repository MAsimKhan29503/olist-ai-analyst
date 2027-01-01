from __future__ import annotations

import json
import pathlib

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import dag, task

PYTHON = "/home/airflow/ml-venv/bin/python"
STAGE = "/opt/project/ml/run_stage.py"
RUNS = pathlib.Path("/opt/project/runs")
ARGS = ("--as-of {{ params.as_of }}"
        "{% if params.force %} --force{% endif %}"
        "{% if params.dry_run %} --dry-run{% endif %}")


@dag(
    dag_id="late_delivery_retraining",
    description="Check data and drift, train a challenger, promote it only if it clearly beats the champion.",
    schedule=None,
    start_date=pendulum.datetime(2018, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    params={"as_of": "2018-08-01", "force": False, "dry_run": True},
    tags=["mlops", "olist"],
)
def late_delivery_retraining():
    check_data = BashOperator(task_id="check_data", bash_command=f"{PYTHON} {STAGE} check " + ARGS)

    @task.branch
    def decide_retrain(**context):
        as_of = context["params"]["as_of"]
        check = json.loads((RUNS / as_of / "check.json").read_text(encoding="utf-8"))
        return "train_challenger" if check["retrain"] else "skip_retraining"

    train_challenger = BashOperator(task_id="train_challenger", bash_command=f"{PYTHON} {STAGE} train " + ARGS)
    apply_gate_decision = BashOperator(task_id="apply_gate_decision", bash_command=f"{PYTHON} {STAGE} promote " + ARGS)
    skip_retraining = EmptyOperator(task_id="skip_retraining")
    done = EmptyOperator(task_id="done", trigger_rule="none_failed_min_one_success")

    branch = decide_retrain()
    check_data >> branch >> [train_challenger, skip_retraining]
    train_challenger >> apply_gate_decision >> done
    skip_retraining >> done


late_delivery_retraining()