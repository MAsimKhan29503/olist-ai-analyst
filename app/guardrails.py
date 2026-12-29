import pathlib
from dataclasses import dataclass
from typing import Optional

import sqlglot
import yaml
from sqlglot import exp

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_ROWS = 100
ALLOWED_SCHEMA = "ai_views"

_doc = yaml.safe_load((ROOT / "semantics" / "semantic_layer.yaml").read_text(encoding="utf-8"))
ALLOWED_TABLES = set(_doc["tables"])

SELECT_TYPES = (exp.Select, exp.Union)
BLOCKED_NODES = tuple(
    getattr(exp, n)
    for n in ("Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge",
              "Command", "Into", "TruncateTable", "Set", "Copy")
    if hasattr(exp, n)
)
BLOCKED_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink", "set_config", "current_setting", "txid_", "version")


@dataclass
class GuardResult:
    ok: bool
    sql: Optional[str] = None
    reason: Optional[str] = None


def _reject(reason):
    return GuardResult(ok=False, reason=reason)


def check(sql):
    if not sql or not sql.strip():
        return _reject("The model returned no query.")

    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.SqlglotError:
        return _reject("The query could not be parsed.")

    if len(statements) != 1:
        return _reject("Only a single query is allowed.")
    tree = statements[0]

    if not isinstance(tree, SELECT_TYPES):
        return _reject("Only SELECT queries are allowed.")
    if tree.find(*BLOCKED_NODES):
        return _reject("The query tries to change data or settings.")

    for f in tree.find_all(exp.Anonymous):
        name = str(f.this).lower()
        if name.startswith(BLOCKED_FUNCTION_PREFIXES):
            return _reject(f"The function {name} is not allowed.")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name, schema = t.name.lower(), (t.db or "").lower()
        if name in cte_names and not schema and not t.catalog:
            continue
        if t.catalog or (schema and schema != ALLOWED_SCHEMA):
            return _reject(f"The table {schema + '.' if schema else ''}{name} is not available.")
        if name not in ALLOWED_TABLES:
            return _reject(f"The table {name} is not available.")

    limit = tree.args.get("limit")
    within = False
    if limit is not None:
        e = limit.expression
        within = isinstance(e, exp.Literal) and e.is_int and int(e.this) <= MAX_ROWS
    if not within:
        tree = tree.limit(MAX_ROWS)

    return GuardResult(ok=True, sql=tree.sql(dialect="postgres", pretty=True))