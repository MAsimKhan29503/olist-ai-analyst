import datetime, json, pathlib, sys
import psycopg2, yaml
from build_expected import load_env, clean

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent


def norm(v):
    if isinstance(v, datetime.datetime) and v.time() == datetime.time(0):
        v = v.date()
    return clean(v)


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def same_value(a, b):
    if is_num(a) and is_num(b):
        return abs(a - b) <= 0.01
    return a == b


def sort_key(row):
    return [f"{x:.2f}" if is_num(x) else str(x) for x in row]


def rows_match(gold, pred, ordered):
    if len(gold) != len(pred):
        return False
    if not ordered:
        gold = sorted(gold, key=sort_key)
        pred = sorted(pred, key=sort_key)
    return all(
        len(g) == len(p) and all(same_value(x, y) for x, y in zip(g, p))
        for g, p in zip(gold, pred)
    )


def run(conn, sql):
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = [[norm(v) for v in r] for r in cur.fetchall()]
    conn.rollback()
    return rows


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "--gold"
    env = load_env()
    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    expected = json.loads((ROOT / "eval" / "expected.json").read_text(encoding="utf-8"))

    if arg == "--gold":
        name = "gold"
        preds = {q["id"]: {"sql": q["sql"]} for q in questions}
    else:
        path = pathlib.Path(arg)
        name = path.stem
        preds = json.loads(path.read_text(encoding="utf-8-sig"))

    conn = psycopg2.connect(
        host="localhost", port=env.get("POSTGRES_PORT", "5437"),
        dbname=env["POSTGRES_DB"], user="ai_reader", password=env["AI_READER_PASSWORD"],
    )

    results = []
    for q in questions:
        sql = (preds.get(q["id"]) or {}).get("sql")
        ordered = "ORDER BY" in q["sql"].upper()
        if not sql:
            ok, reason = False, "no_sql"
        else:
            try:
                got = run(conn, sql)
                gold = expected[q["id"]]["rows"]
                if got and gold and len(got[0]) != len(gold[0]):
                    ok, reason = False, "wrong_columns"
                elif rows_match(gold, got, ordered):
                    ok, reason = True, ""
                else:
                    ok, reason = False, "wrong_rows"
            except psycopg2.Error as e:
                conn.rollback()
                ok, reason = False, "sql_error: " + str(e).strip().splitlines()[0]
        results.append({"id": q["id"], "category": q["category"], "split": q["split"], "ok": ok, "reason": reason})
        print(f"{q['id']}  {'PASS' if ok else 'FAIL'}  {q['category']:<16} [{q['split']}]  {reason}")

    def rate(rows):
        n = len(rows)
        k = sum(r["ok"] for r in rows)
        return f"{k}/{n} = {100 * k / n:.0f}%" if n else "n/a"

    print("\n== Accuracy ==")
    print("overall:", rate(results))
    for s in ("dev", "test"):
        print(f"{s}:", rate([r for r in results if r["split"] == s]))
    for c in sorted({r["category"] for r in results}):
        print(f"  {c:<16}", rate([r for r in results if r["category"] == c]))

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{name}_scored.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()