import sys

from db import connect
from llm import make_llm
from pipeline import answer

question = " ".join(sys.argv[1:])
result = answer(question, make_llm(), connect())

print("status:  ", result["status"])
if result["message"]:
    print("message: ", result["message"])
if result["sql"]:
    print("sql:\n" + result["sql"])
if result["rows"]:
    print("columns: ", result["columns"])
    for row in result["rows"][:8]:
        print("  ", row)
print(f"repaired: {result['repaired']}   llm: {result['llm_seconds']}s   db: {result['db_seconds']}s")