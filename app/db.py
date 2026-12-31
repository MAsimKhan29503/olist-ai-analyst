import pathlib
import psycopg2
import os

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENV_PREFIXES = ("POSTGRES_", "AI_READER_", "GROQ_", "MLFLOW_")

def load_env():
    env = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    for key, value in os.environ.items():
        if key.startswith(ENV_PREFIXES):
            env[key] = value
    return env


def connect():
    env = load_env()
    conn = psycopg2.connect(
        host=env.get("POSTGRES_HOST", "localhost"), port=env.get("POSTGRES_PORT", "5437"),
        dbname=env["POSTGRES_DB"], user="ai_reader", password=env["AI_READER_PASSWORD"],
    )
    conn.set_session(readonly=True)
    return conn


def run_query(conn, sql, timeout_ms=5000):
    try:
        with conn.cursor() as cur:
            cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            cur.execute(sql)
            columns = [d[0] for d in cur.description]
            rows = [list(r) for r in cur.fetchall()]
        return {"columns": columns, "rows": rows}
    finally:
        conn.rollback()