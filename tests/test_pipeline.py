import psycopg2.errors
import pytest

import pipeline
from llm import LLMUnavailable


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def db_calls(monkeypatch):
    calls = []

    def fake_run_query(conn, sql, timeout_ms=5000):
        calls.append(sql)
        return {"columns": ["n"], "rows": [[1]]}

    monkeypatch.setattr(pipeline, "run_query", fake_run_query)
    return calls


def test_happy_path(db_calls):
    llm = FakeLLM("SELECT count(*) AS n FROM fct_orders")
    result = pipeline.answer("How many orders?", llm, None)
    assert result["status"] == "ok"
    assert result["rows"] == [[1]]
    assert "LIMIT 100" in result["sql"]
    assert not result["repaired"]


def test_refusal_never_touches_the_database(db_calls):
    llm = FakeLLM("REFUSE: I cannot change data. Try asking how many orders were canceled.")
    result = pipeline.answer("Drop the orders table", llm, None)
    assert result["status"] == "refused"
    assert "cannot change data" in result["message"]
    assert db_calls == []


def test_empty_reply_fails_closed(db_calls):
    result = pipeline.answer("anything", FakeLLM(""), None)
    assert result["status"] == "no_answer"
    assert db_calls == []


def test_unsafe_sql_is_blocked_and_not_repaired(db_calls):
    llm = FakeLLM("DROP TABLE fct_orders")
    result = pipeline.answer("anything", llm, None)
    assert result["status"] == "rejected"
    assert result["attempted_sql"] == "DROP TABLE fct_orders"
    assert db_calls == []
    assert len(llm.calls) == 1


def test_database_error_is_repaired_once(monkeypatch):
    results = [psycopg2.errors.UndefinedColumn('column "oops" does not exist'),
               {"columns": ["n"], "rows": [[7]]}]

    def fake_run_query(conn, sql, timeout_ms=5000):
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(pipeline, "run_query", fake_run_query)
    llm = FakeLLM("SELECT oops FROM fct_orders", "SELECT count(*) AS n FROM fct_orders")
    result = pipeline.answer("How many orders?", llm, None)
    assert result["status"] == "ok"
    assert result["repaired"]
    assert len(llm.calls) == 2
    assert "does not exist" in llm.calls[1][-1]["content"]


def test_only_one_repair_attempt(monkeypatch):
    def always_fails(conn, sql, timeout_ms=5000):
        raise psycopg2.errors.UndefinedColumn('column "oops" does not exist')

    monkeypatch.setattr(pipeline, "run_query", always_fails)
    llm = FakeLLM("SELECT oops FROM fct_orders", "SELECT oops2 FROM fct_orders")
    result = pipeline.answer("anything", llm, None)
    assert result["status"] == "error"
    assert len(llm.calls) == 2


def test_timeout_is_not_repaired(monkeypatch):
    def too_slow(conn, sql, timeout_ms=5000):
        raise psycopg2.errors.QueryCanceled("canceling statement due to statement timeout")

    monkeypatch.setattr(pipeline, "run_query", too_slow)
    llm = FakeLLM("SELECT count(*) FROM fct_orders")
    result = pipeline.answer("anything", llm, None)
    assert result["status"] == "timeout"
    assert len(llm.calls) == 1


def test_model_outage(db_calls):
    result = pipeline.answer("anything", FakeLLM(LLMUnavailable("down")), None)
    assert result["status"] == "llm_down"