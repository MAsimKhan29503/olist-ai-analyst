import datetime, hashlib, json, pathlib, sys, time
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from cache import QueryCache
from db import connect, load_env
from llm import make_llm
from pipeline import SYSTEM, answer

sys.stdout.reconfigure(encoding="utf-8")


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))] if s else 0


def stats(rows, key):
    v = [r[key] for r in rows]
    return f"p50 {pct(v, 50):7.3f}s   p95 {pct(v, 95):7.3f}s   max {max(v):7.3f}s"


def run_pass(label, questions, llm, conn, cache, pause):
    rows = []
    for q in questions:
        start = time.time()
        res = answer(q["question"], llm, conn, cache)
        total = time.time() - start
        rows.append({"id": q["id"], "total": round(total, 3), "llm": res["llm_seconds"],
                     "db": res["db_seconds"], "hit": res["cache_hit"], "status": res["status"]})
        print(f"{label} {q['id']}  total {total:7.3f}s  hit={res['cache_hit']}  {res['status']}")
        if not res["cache_hit"]:
            time.sleep(pause)
    return rows


def main():
    env = load_env()
    pause = float(env.get("GROQ_PAUSE", "3"))
    llm, conn = make_llm(), connect()
    cache = QueryCache(SYSTEM)
    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))

    cold = run_pass("cold", questions, llm, conn, cache, pause)
    warm = run_pass("warm", questions, llm, conn, cache, pause)

    print("\n== Cold (cache empty) ==")
    for key in ("total", "llm", "db"):
        print(f"{key:<6}", stats(cold, key))
    print("\n== Warm (same questions again) ==")
    print("total ", stats(warm, "total"))
    print(f"\ncache hits {cache.hits}, misses {cache.misses}")
    p50, p95 = pct([r["total"] for r in cold], 50), pct([r["total"] for r in cold], 95)
    print(f"Targets p50 < 2s, p95 < 5s.  Cold: p50 {'MET' if p50 < 2 else 'NOT met'}, p95 {'MET' if p95 < 5 else 'NOT met'}")

    out = ROOT / "eval" / "results" / "latency.json"
    out.write_text(json.dumps({
        "model": env["GROQ_MODEL"], "date": datetime.date.today().isoformat(),
        "prompt_sha": hashlib.sha256(SYSTEM.encode()).hexdigest()[:12],
        "cold": cold, "warm": warm}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()