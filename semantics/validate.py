import pathlib, sys
import psycopg2, yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from build_expected import load_env

env = load_env()
doc = yaml.safe_load((ROOT / "semantics" / "semantic_layer.yaml").read_text(encoding="utf-8"))

conn = psycopg2.connect(
    host="localhost", port=env.get("POSTGRES_PORT", "5437"),
    dbname=env["POSTGRES_DB"], user="ai_reader", password=env["AI_READER_PASSWORD"],
)
with conn.cursor() as cur:
    cur.execute("SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'ai_views'")
    actual = {}
    for t, c in cur.fetchall():
        actual.setdefault(t, set()).add(c)

problems = []
for t in actual:
    if t not in doc["tables"]:
        problems.append(f"view {t} is not described in the YAML")
for t, spec in doc["tables"].items():
    if t not in actual:
        problems.append(f"YAML table {t} does not exist in ai_views")
        continue
    documented = set(spec["columns"])
    for c in sorted(actual[t] - documented):
        problems.append(f"{t}.{c} exists but is not described")
    for c in sorted(documented - actual[t]):
        problems.append(f"{t}.{c} is described but does not exist")

if problems:
    print("PROBLEMS:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print(f"OK: {len(actual)} views, all columns documented and none invented.")