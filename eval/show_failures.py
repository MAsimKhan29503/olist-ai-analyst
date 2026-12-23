import json, pathlib, sys
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")

name = sys.argv[1] if len(sys.argv) > 1 else "baseline_predictions"
show_all = "--all" in sys.argv

preds = json.loads((ROOT / "eval" / "results" / f"{name}.json").read_text(encoding="utf-8-sig"))
scored = json.loads((ROOT / "eval" / "results" / f"{name}_scored.json").read_text(encoding="utf-8"))
questions = {q["id"]: q for q in yaml.safe_load((ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))}

for r in scored:
    if r["ok"] or (r["split"] == "test" and not show_all):
        continue
    q = questions[r["id"]]
    print("=" * 70)
    print(f"{r['id']} [{r['split']}] {r['reason']}: {q['question']}")
    print("--- model SQL ---")
    print((preds[r["id"]]["sql"] or "").strip())
    print("--- gold SQL ---")
    print(q["sql"].strip())