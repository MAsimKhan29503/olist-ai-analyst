import datetime, json, pathlib, re, sys, time
import psycopg2, yaml
from groq import Groq
from build_expected import load_env

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent

SYSTEM = (
    "You are a PostgreSQL expert. Given a database schema and a question, "
    "reply with exactly one SQL SELECT query that answers it. "
    "Reply with SQL only: no explanation and no markdown."
)


def get_schema(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'ai_views' ORDER BY table_name, ordinal_position"
        )
        rows = cur.fetchall()
    conn.rollback()
    tables = {}
    for t, c, d in rows:
        tables.setdefault(t, []).append(f"{c} {d}")
    return "\n".join(f"{t}({', '.join(cols)})" for t, cols in tables.items())


def extract_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


def ask(client, model, schema, question):
    user = f"Schema (PostgreSQL, tables can be used without a schema prefix):\n{schema}\n\nQuestion: {question}"
    for attempt in range(4):
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=model, temperature=0, max_tokens=2000,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            )
            raw = resp.choices[0].message.content or ""
            return raw, time.time() - start
        except Exception as e:
            wait = 5 * 2 ** attempt
            print(f"   retry in {wait}s after: {str(e)[:120]}")
            time.sleep(wait)
    return None, None


def main():
    env = load_env()
    client = Groq(api_key=env["GROQ_API_KEY"])
    model = env.get("GROQ_MODEL", "")
    if not model or model.startswith("put_model"):
        print("GROQ_MODEL is not set. Models available to your key:")
        for m in client.models.list().data:
            print("  ", m.id)
        return

    conn = psycopg2.connect(
        host="localhost", port=env.get("POSTGRES_PORT", "5437"),
        dbname=env["POSTGRES_DB"], user="ai_reader", password=env["AI_READER_PASSWORD"],
    )
    schema = get_schema(conn)
    print("Schema the model sees:\n" + schema + "\n")

    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    preds = {"_meta": {"model": model, "temperature": 0, "variant": "baseline_schema_only",
                       "date": datetime.date.today().isoformat()}}
    for q in questions:
        raw, latency = ask(client, model, schema, q["question"])
        sql = extract_sql(raw) if raw else None
        preds[q["id"]] = {"sql": sql, "raw": raw, "latency_s": round(latency, 2) if latency else None}
        print(f"{q['id']}  {latency or 0:.2f}s  {(sql or 'NO ANSWER')[:90]!r}")
        time.sleep(2)

    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    (out / "baseline_predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nSaved eval/results/baseline_predictions.json")


if __name__ == "__main__":
    main()