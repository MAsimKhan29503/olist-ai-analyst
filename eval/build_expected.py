import datetime, decimal, json, pathlib, sys, time
import psycopg2, yaml

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_env():
    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def clean(v):
    if isinstance(v, (decimal.Decimal, float)):
        return round(float(v), 2)
    if isinstance(v, (datetime.date, datetime.datetime)):
        return v.isoformat()
    return v


def main():
    env = load_env()
    conn = psycopg2.connect(
        host="localhost",
        port=env.get("POSTGRES_PORT", "5437"),
        dbname=env["POSTGRES_DB"],
        user="ai_reader",
        password=env["AI_READER_PASSWORD"],
    )
    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate question ids"

    expected = {}
    for q in questions:
        with conn.cursor() as cur:
            start = time.time()
            cur.execute(q["sql"])
            columns = [d[0] for d in cur.description]
            rows = [[clean(v) for v in r] for r in cur.fetchall()]
        conn.rollback()
        expected[q["id"]] = {"columns": columns, "rows": rows}
        flag = "  <-- over 100 rows!" if len(rows) > 100 else ""
        print(f"{q['id']}  {q['category']:<16} {len(rows):>3} rows  {time.time()-start:.2f}s  first: {rows[0] if rows else None}{flag}")

    out = ROOT / "eval" / "expected.json"
    out.write_text(json.dumps(expected, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {len(expected)} answers to {out}")


if __name__ == "__main__":
    main()