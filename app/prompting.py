import pathlib, re
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEMANTIC_PATH = ROOT / "semantics" / "semantic_layer.yaml"

INSTRUCTIONS = """You are an analytics assistant for a business manager who does not know SQL.
You write PostgreSQL queries over the database described below.

Rules:
- Reply with exactly one SQL SELECT query and nothing else: no explanation and no markdown.
- Use only the tables and columns described. Follow the metric definitions, the time rules,
  the allowed values and the output conventions exactly.
- If the question must be refused according to the refusal section, reply with the single
  refusal line described there instead of SQL.

Semantic layer (YAML):
"""


def build_system_prompt(path=SEMANTIC_PATH):
    doc = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=1000)
    return INSTRUCTIONS + text


def is_refusal(text):
    return (text or "").strip().upper().startswith("REFUSE")


def extract_sql(text):
    if not text or is_refusal(text):
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()