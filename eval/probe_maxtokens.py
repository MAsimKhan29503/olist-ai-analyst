import pathlib, sys

from groq import Groq

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from db import load_env
from prompting import build_system_prompt

env = load_env()
client = Groq(api_key=env["GROQ_API_KEY"], max_retries=0)
messages = [{"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": "Question: How many orders are there?"}]

raw = client.chat.completions.with_raw_response.create(
    model=env["GROQ_MODEL"], messages=messages, temperature=0, max_tokens=4000)
resp = raw.parse()
print("prompt tokens", resp.usage.prompt_tokens, " completion tokens", resp.usage.completion_tokens)
for k, v in raw.headers.items():
    if k.lower().startswith(("x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens")):
        print("  ", k, "=", v)