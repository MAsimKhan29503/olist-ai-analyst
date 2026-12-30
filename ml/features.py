import pathlib
import sys

import pandas as pd
import psycopg2

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from db import load_env

NUMERIC = ["promised_days", "purchase_dow", "purchase_hour", "items_count", "items_value_brl",
           "freight_value_brl", "freight_ratio", "n_sellers", "total_weight_g",
           "total_volume_cm3", "same_state"]
CATEGORICAL = ["main_category", "customer_state", "seller_state"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_late"

TRAIN_END = "2018-01-01"    # train: purchases before this date
VALID_END = "2018-04-01"    # validation: from TRAIN_END up to this date
DATA_END = "2018-09-01"     # test: from VALID_END up to this date


def load_labeled():
    env = load_env()
    conn = psycopg2.connect(
        host=env.get("POSTGRES_HOST", "localhost"), port=env.get("POSTGRES_PORT", "5437"),
        dbname=env["POSTGRES_DB"], user=env["POSTGRES_USER"], password=env["POSTGRES_PASSWORD"],
    )
    sql = ("SELECT order_id, purchase_date, " + ", ".join(FEATURES) + ", " + TARGET +
           " FROM ml.v_late_delivery_features"
           " WHERE is_late IS NOT NULL AND purchase_date >= '2017-01-01' AND purchase_date < %s"
           " ORDER BY purchased_at")
    with conn.cursor() as cur:
        cur.execute(sql, (DATA_END,))
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
    conn.close()

    df = pd.DataFrame(rows, columns=columns)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df[TARGET] = df[TARGET].astype(int)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    return df


def split(df):
    train = df[df["purchase_date"] < TRAIN_END]
    valid = df[(df["purchase_date"] >= TRAIN_END) & (df["purchase_date"] < VALID_END)]
    test = df[df["purchase_date"] >= VALID_END]
    return train, valid, test