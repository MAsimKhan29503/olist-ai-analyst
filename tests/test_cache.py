import pipeline
from cache import QueryCache
from llm import LLMUnavailable


class CountingLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def fake_db(monkeypatch):
    monkeypatch.setattr(pipeline, "run_query",
                        lambda conn, sql, timeout_ms=5000: {"columns": ["n"], "rows": [[1]]})


def test_second_identical_question_is_a_cache_hit(monkeypatch):
    fake_db(monkeypatch)
    cache = QueryCache(pipeline.SYSTEM)
    llm = CountingLLM("SELECT count(*) AS n FROM fct_orders")
    first = pipeline.answer("How many orders?", llm, None, cache)
    second = pipeline.answer("  how many ORDERS ", llm, None, cache)
    assert not first["cache_hit"] and second["cache_hit"]
    assert llm.calls == 1
    assert second["rows"] == first["rows"]
    assert second["llm_seconds"] == 0.0


def test_refusals_are_cached(monkeypatch):
    fake_db(monkeypatch)
    cache = QueryCache(pipeline.SYSTEM)
    llm = CountingLLM("REFUSE: I cannot change data.")
    pipeline.answer("drop it", llm, None, cache)
    again = pipeline.answer("drop it", llm, None, cache)
    assert again["status"] == "refused" and again["cache_hit"]
    assert llm.calls == 1


def test_failures_are_not_cached(monkeypatch):
    fake_db(monkeypatch)
    cache = QueryCache(pipeline.SYSTEM)
    llm = CountingLLM(LLMUnavailable("down"), "SELECT count(*) AS n FROM fct_orders")
    first = pipeline.answer("How many orders?", llm, None, cache)
    second = pipeline.answer("How many orders?", llm, None, cache)
    assert first["status"] == "llm_down"
    assert second["status"] == "ok" and not second["cache_hit"]


def test_a_new_prompt_never_reuses_old_entries():
    old, new = QueryCache("prompt version 1"), QueryCache("prompt version 2")
    assert old.key("How many orders?") != new.key("How many orders?")