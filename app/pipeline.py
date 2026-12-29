import time

import psycopg2
import psycopg2.errors

from db import run_query
from guardrails import check
from llm import LLMUnavailable
from prompting import build_system_prompt, extract_sql, is_refusal

SYSTEM = build_system_prompt()
NO_ANSWER = ("I could not produce a safe answer to that question. "
             "Try asking about orders, revenue, delivery times or products.")


def _refusal_reason(raw):
    text = raw.strip()
    reason = text.split(":", 1)[1].strip() if ":" in text else ""
    return reason or "That question is outside what this assistant can answer."


def _answer(question, llm, conn):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]
    timing = {"llm_seconds": 0.0, "db_seconds": 0.0}
    repaired = False

    def out(status, message="", sql=None, attempted_sql=None, columns=None, rows=None):
        return {"status": status, "message": message, "sql": sql, "attempted_sql": attempted_sql,
                "columns": columns or [], "rows": rows or [], "repaired": repaired,
                "llm_seconds": round(timing["llm_seconds"], 2), "db_seconds": round(timing["db_seconds"], 2)}

    for attempt in (1, 2):
        start = time.time()
        try:
            raw = llm(messages)
        except LLMUnavailable:
            return out("llm_down", "The language model is not available right now. Please try again in a moment.")
        timing["llm_seconds"] += time.time() - start

        if is_refusal(raw):
            return out("refused", _refusal_reason(raw))

        sql = extract_sql(raw)
        guard = check(sql)
        if not guard.ok:
            if not sql:
                return out("no_answer", NO_ANSWER)
            return out("rejected", f"That query was blocked. {guard.reason}", attempted_sql=sql)

        start = time.time()
        try:
            data = run_query(conn, guard.sql)
        except psycopg2.errors.QueryCanceled:
            timing["db_seconds"] += time.time() - start
            return out("timeout", "That question took too long to answer. Try a narrower one, "
                                  "for example a shorter date range.", sql=guard.sql)
        except psycopg2.Error as e:
            timing["db_seconds"] += time.time() - start
            error_text = str(e).strip().splitlines()[0]
            if attempt == 2:
                return out("error", f"The query failed: {error_text}", sql=guard.sql)
            repaired = True
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"The database returned this error:\n{error_text}\n"
                                            "Fix the query. Reply with SQL only."},
            ]
            continue

        timing["db_seconds"] += time.time() - start
        return out("ok", sql=guard.sql, columns=data["columns"], rows=data["rows"])

def answer(question, llm, conn, cache=None):
    if cache is None:
        result = _answer(question, llm, conn)
        result["cache_hit"] = False
        return result
    key = cache.key(question)
    hit = cache.get(key)
    if hit is not None:
        return {**hit, "cache_hit": True, "llm_seconds": 0.0, "db_seconds": 0.0}
    result = _answer(question, llm, conn)
    result["cache_hit"] = False
    if result["status"] in ("ok", "refused"):
        cache.put(key, result)
    return result