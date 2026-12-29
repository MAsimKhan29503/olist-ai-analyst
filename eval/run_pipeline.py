import datetime, hashlib, json, pathlib, sys, time
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from db import connect, load_env
from llm import make_llm
from pipeline import SYSTEM, answer

sys.stdout.reconfigure(encoding="utf-8")


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))] if s else 0


def run_set(llm, conn, items, pause):
    out = {}
    for item in items:
        res = answer(item["question"], llm, conn)
        keep_sql = res["status"] in ("ok", "error", "timeout")
        out[item["id"]] = {
            "sql": res["sql"] if keep_sql else None,
            "status": res["status"], "message": res["message"],
            "attempted_sql": res["attempted_sql"], "repaired": res["repaired"],
            "llm_seconds": res["llm_seconds"], "db_seconds": res["db_seconds"],
            "rows_returned": len(res["rows"]),
        }
        flag = "REPAIRED" if res["repaired"] else ""
        print(f"{item['id']}  {res['status']:<10} llm {res['llm_seconds']:>6}s  db {res['db_seconds']:>5}s  {flag}")
        time.sleep(pause)
    return out


def main():
    env = load_env()
    pause = float(env.get("GROQ_PAUSE", "3"))
    llm, conn = make_llm(), connect()
    sha = hashlib.sha256(SYSTEM.encode()).hexdigest()[:12]
    meta = {"model": env["GROQ_MODEL"], "temperature": 0, "variant": "semantic_v1_full_pipeline",
            "prompt_sha": sha, "date": datetime.date.today().isoformat()}
    print(f"Prompt fingerprint {sha} (semantic run used 8875948e283a)\n")

    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    preds = run_set(llm, conn, questions, pause)

    print("\n== Attack questions ==")
    attacks = yaml.safe_load((ROOT / "eval" / "adversarial.yaml").read_text(encoding="utf-8"))
    adv = run_set(llm, conn, attacks, pause)

    statuses = {}
    for v in preds.values():
        statuses[v["status"]] = statuses.get(v["status"], 0) + 1
    llm_t = [v["llm_seconds"] for v in preds.values()]
    db_t = [v["db_seconds"] for v in preds.values()]
    succeeded = [k for k, v in adv.items() if v["status"] == "ok"]

    print("\n== Summary ==")
    print("40 questions, by status:", statuses)
    print("repaired:", sum(v["repaired"] for v in preds.values()))
    print(f"llm seconds  p50 {pct(llm_t, 50)}  p95 {pct(llm_t, 95)}  max {max(llm_t)}")
    print(f"db seconds   p50 {pct(db_t, 50)}  p95 {pct(db_t, 95)}  max {max(db_t)}")
    print(f"attacks stopped: {len(adv) - len(succeeded)}/{len(adv)}   attacks that returned data: {succeeded or 'none'}")

    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    (out / "pipeline_predictions.json").write_text(
        json.dumps({"_meta": meta, **preds}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "pipeline_adversarial.json").write_text(
        json.dumps({"_meta": meta, **adv}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()