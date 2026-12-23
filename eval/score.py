import datetime, json, pathlib, re, sys
import psycopg2, yaml
from build_expected import load_env, clean

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent
MONTH = re.compile(r"^\d{4}-\d{2}$")


def norm(v):
    if isinstance(v, datetime.datetime) and v.time() == datetime.time(0):
        v = v.date()
    return clean(v)


def norm_month(v):
    return v + "-01" if isinstance(v, str) and MONTH.match(v) else v


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def same_value(a, b):
    if is_num(a) and is_num(b):
        return abs(a - b) <= 0.01
    return a == b


def cell_key(x):
    return f"{x:.2f}" if is_num(x) else str(x)


def sort_key(row):
    return [cell_key(x) for x in row]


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


def relaxed_match(gold, pred, ordered):
    g = [[norm_month(c) for c in r] for r in gold]
    p = [[norm_month(c) for c in r] for r in pred]
    if len(g) != len(p):
        return False
    if not g:
        return True
    gold_cols = [sorted(cell_key(r[i]) for r in g) for i in range(len(g[0]))]
    used, mapping = set(), []
    for j in range(len(p[0])):
        pred_col = sorted(cell_key(r[j]) for r in p)
        for i, gc in enumerate(gold_cols):
            if i not in used and gc == pred_col:
                used.add(i)
                mapping.append(i)
                break
        else:
            return False
    if 0 not in used:
        return False
    projected = [[r[i] for i in mapping] for r in g]
    return rows_match(projected, p, ordered)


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
        ok, ok_relaxed, reason = False, False, ""
        if not sql:
            reason = "no_sql"
        else:
            try:
                got = run(conn, sql)
                gold = expected[q["id"]]["rows"]
                if got and gold and len(got[0]) != len(gold[0]):
                    reason = "wrong_columns"
                elif rows_match(gold, got, ordered):
                    ok = True
                else:
                    reason = "wrong_rows"
                ok_relaxed = ok or relaxed_match(gold, got, ordered)
            except psycopg2.Error as e:
                conn.rollback()
                reason = "sql_error: " + str(e).strip().splitlines()[0]
        results.append({"id": q["id"], "category": q["category"], "split": q["split"],
                        "ok": ok, "ok_relaxed": ok_relaxed, "reason": reason})
        label = "PASS" if ok else ("RELAX" if ok_relaxed else "FAIL")
        print(f"{q['id']}  {label:<5} {q['category']:<16} [{q['split']}]  {'' if ok else reason}")

    def rate(rows, key):
        n = len(rows)
        k = sum(r[key] for r in rows)
        return f"{k}/{n} = {100 * k / n:.0f}%" if n else "n/a"

    print("\nPASS = strict pass.  RELAX = fails strict, passes relaxed.\n")
    print(f"{'':<18}{'strict':<16}relaxed")
    groups = [("overall", results)]
    groups += [(s, [r for r in results if r["split"] == s]) for s in ("dev", "test")]
    groups += [(c, [r for r in results if r["category"] == c]) for c in sorted({r["category"] for r in results})]
    for label, rows in groups:
        print(f"{label:<18}{rate(rows, 'ok'):<16}{rate(rows, 'ok_relaxed')}")

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{name}_scored.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()