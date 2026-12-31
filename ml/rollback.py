import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import mlflow
from mlflow import MlflowClient

from db import load_env

MODEL_NAME = "late-delivery-model"

env = load_env()
mlflow.set_tracking_uri(env.get("MLFLOW_TRACKING_URI", "http://localhost:5050"))
client = MlflowClient()

current = client.get_model_version_by_alias(MODEL_NAME, "champion")
previous = client.get_model_version_by_alias(MODEL_NAME, "previous_champion")
client.set_registered_model_alias(MODEL_NAME, "champion", previous.version)
client.set_registered_model_alias(MODEL_NAME, "previous_champion", current.version)
print(f"Rolled back: champion is now version {previous.version} (was {current.version}).")