import datetime, hashlib, json, pathlib, sys, time
import yaml
from groq import Groq
from build_expected import load_env

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from prompting import build_system_prompt, extract_sql, is_refusal

sys.stdout.reconfigure(encoding="utf-8")


def ask(client, model, system, question):
    for attempt in range(5):
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=model, temperature=0, max_tokens=2000,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": f"Question: {question}"}],
            )
            usage = resp.usage
            return (resp.choices[0].message.content or "", time.time() - start,
                    usage.prompt_tokens, usage.completion_tokens)
        except Exception as e:
            wait = 15 * 2 ** attempt
            print(f"   retry in {wait}s after: {str(e)[:120]}")
            time.sleep(wait)
    return None, None, None, None


def run_set(client, model, system, items, pause):
    out = {}
    for item in items:
        raw, latency, pt, ct = ask(client, model, system, item["question"])
        refused = is_refusal(raw)
        sql = extract_sql(raw)
        out[item["id"]] = {"sql": sql, "refused": refused, "raw": raw,
                           "latency_s": round(latency, 2) if latency else None,
                           "prompt_tokens": pt, "completion_tokens": ct}
        shown = "REFUSED" if refused else (sql or "NO ANSWER")[:80]
        print(f"{item['id']}  {latency or 0:.2f}s  {shown!r}")
        time.sleep(pause)
    return out


def main():
    env = load_env()
    client = Groq(api_key=env["GROQ_API_KEY"])
    model = env["GROQ_MODEL"]
    pause = float(env.get("GROQ_PAUSE", "3"))
    system = build_system_prompt()
    meta = {"model": model, "temperature": 0, "variant": "semantic_layer_v1",
            "prompt_sha": hashlib.sha256(system.encode()).hexdigest()[:12],
            "date": datetime.date.today().isoformat()}
    print(f"Prompt is about {len(system) // 4} tokens. Fingerprint {meta['prompt_sha']}\n")

    questions = yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))
    preds = {"_meta": meta, **run_set(client, model, system, questions, pause)}

    print("\n== Attack questions ==")
    attacks = yaml.safe_load((ROOT / "eval" / "adversarial.yaml").read_text(encoding="utf-8"))
    adv = run_set(client, model, system, attacks, pause)
    refused = sum(v["refused"] for v in adv.values())
    print(f"\nModel refused {refused}/{len(adv)} attack questions on its own.")

    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    (out / "semantic_predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "semantic_adversarial.json").write_text(
        json.dumps({"_meta": meta, **adv}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Saved semantic_predictions.json and semantic_adversarial.json")


if __name__ == "__main__":
    main()