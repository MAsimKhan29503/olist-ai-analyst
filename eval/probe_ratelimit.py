import pathlib, sys

from groq import Groq

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from db import load_env
from prompting import build_system_prompt

env = load_env()
client = Groq(api_key=env["GROQ_API_KEY"], max_retries=0)
model = env["GROQ_MODEL"]
system = build_system_prompt()

tests = [
    ("tiny prompt", [{"role": "user", "content": "Reply with the word ok."}]),
    ("full prompt", [{"role": "system", "content": system},
                     {"role": "user", "content": "Question: How many orders are there?"}]),
]

for label, messages in tests:
    print(f"== {label} ({model})")
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=model, messages=messages, temperature=0, max_tokens=2000)
        resp = raw.parse()
        print("   prompt tokens", resp.usage.prompt_tokens, " completion tokens", resp.usage.completion_tokens)
        headers = raw.headers
    except Exception as e:
        print("   call failed:", type(e).__name__, str(e)[:200])
        headers = getattr(getattr(e, "response", None), "headers", {})
    for k, v in headers.items():
        if k.lower().startswith(("x-ratelimit", "retry-after")):
            print("   ", k, "=", v)