import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(name):
    rows = json.loads((ROOT / "eval" / "results" / f"{name}_scored.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in rows}


a_name, b_name = sys.argv[1], sys.argv[2]
a, b = load(a_name), load(b_name)


def rate(rows, key):
    n = len(rows)
    return f"{sum(r[key] for r in rows)}/{n}"


def group(d, pred):
    return [r for r in d.values() if pred(r)]


print(f"{'':<18}{'strict':<18}{'relaxed'}")
print(f"{'':<18}{'before -> after':<18}before -> after")
sections = [("overall", lambda r: True), ("dev", lambda r: r["split"] == "dev"), ("test", lambda r: r["split"] == "test")]
cats = sorted({r["category"] for r in a.values()})
sections += [(c, (lambda c: lambda r: r["category"] == c)(c)) for c in cats]
for label, pred in sections:
    ra, rb = group(a, pred), group(b, pred)
    print(f"{label:<18}{rate(ra, 'ok') + ' -> ' + rate(rb, 'ok'):<18}{rate(ra, 'ok_relaxed') + ' -> ' + rate(rb, 'ok_relaxed')}")

fixed = [i for i in a if not a[i]["ok"] and b[i]["ok"]]
broke = [i for i in a if a[i]["ok"] and not b[i]["ok"]]
still = [i for i in a if not b[i]["ok"]]
print("\nFixed (strict):    ", ", ".join(fixed) or "none")
print("Got worse (strict):", ", ".join(broke) or "none")
print("Still failing:     ", ", ".join(f"{i} ({b[i]['reason'] or 'ok'})" for i in still) or "none")