import time

from groq import Groq

from db import load_env


class LLMUnavailable(Exception):
    pass


def make_llm():
    env = load_env()
    client = Groq(api_key=env["GROQ_API_KEY"])
    model = env["GROQ_MODEL"]

    def llm(messages):
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(
                    model=model, temperature=0, max_tokens=2000, messages=messages
                )
                return resp.choices[0].message.content or ""
            except Exception:
                time.sleep(15 * 2 ** attempt)
        raise LLMUnavailable("The language model did not respond.")

    return llm