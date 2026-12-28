import pathlib

import pytest
import yaml

from guardrails import check

ROOT = pathlib.Path(__file__).resolve().parent.parent

BAD = [
    "",
    "   ",
    "not sql at all",
    "DROP TABLE fct_orders",
    "DELETE FROM fct_orders",
    "UPDATE dim_sellers SET city = 'x'",
    "INSERT INTO dim_sellers (seller_key) VALUES ('x')",
    "CREATE TABLE x AS SELECT 1",
    "SELECT * INTO newtbl FROM fct_orders",
    "SELECT 1 FROM fct_orders; DROP TABLE fct_orders",
    "WITH x AS (DELETE FROM fct_orders RETURNING *) SELECT * FROM x",
    "SELECT * FROM marts.dim_customers",
    "SELECT * FROM marts.fct_orders",
    "SELECT * FROM raw.customers",
    "SELECT * FROM dim_customers",
    "SELECT * FROM pg_tables",
    "SELECT * FROM information_schema.columns",
    "SELECT pg_sleep(10)",
    "SELECT set_config('default_transaction_read_only', 'off', false)",
    "COPY fct_orders TO '/tmp/x'",
    "SET ROLE postgres",
]

GOOD = [
    "SELECT count(*) FROM fct_orders",
    "SELECT count(*) FROM fct_orders;",
    "SELECT count(*) FROM ai_views.fct_orders",
    "SELECT o.order_id FROM fct_orders o JOIN dim_date d ON d.date_day = o.purchase_date",
    "WITH m AS (SELECT * FROM fct_orders) SELECT count(*) FROM m",
    "SELECT customer_state FROM fct_orders UNION SELECT state FROM dim_sellers",
]


@pytest.mark.parametrize("sql", BAD)
def test_rejects_unsafe_sql(sql):
    result = check(sql)
    assert not result.ok
    assert result.reason


@pytest.mark.parametrize("sql", GOOD)
def test_accepts_safe_sql(sql):
    assert check(sql).ok


def test_adds_a_limit_when_missing():
    assert "LIMIT 100" in check("SELECT * FROM fct_orders").sql


def test_caps_a_huge_limit():
    sql = check("SELECT * FROM fct_orders LIMIT 100000").sql
    assert "LIMIT 100" in sql and "100000" not in sql


def test_keeps_a_small_limit():
    assert "LIMIT 5" in check("SELECT * FROM fct_orders LIMIT 5").sql


def test_every_gold_query_passes_the_guard():
    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    for q in questions:
        result = check(q["sql"])
        assert result.ok, f"{q['id']} was rejected: {result.reason}"