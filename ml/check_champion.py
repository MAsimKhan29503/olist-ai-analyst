import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "app"))

import mlflow

from db import load_env
from features import FEATURES, load_labeled, split

env = load_env()
mlflow.set_tracking_uri(env.get("MLFLOW_TRACKING_URI", "http://localhost:5050"))

model = mlflow.sklearn.load_model("models:/late-delivery-model@champion")
_, valid, _ = split(load_labeled())
sample = valid[FEATURES].head(5)
print(model.predict_proba(sample)[:, 1].round(3))
print("Loaded the champion by alias and scored 5 orders.")