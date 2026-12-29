"""Generate 5 user questions per recipe with the LLM -> data/ground_truth.csv"""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from cooking_assistant.ingest import load_documents
from cooking_assistant.llm import chat, parse_json
from cooking_assistant.rag import format_doc

PROMPT = """You are a home cook using a recipe assistant. Based on the recipe below, write
5 different questions you might ask. The recipe should be the answer, but do not
copy its wording and do not always say the dish name; some questions should
describe ingredients, constraints or the problem instead.
Return JSON: {{"questions": ["q1", ..., "q5"]}}

{recipe}"""

OUT = Path(__file__).parent.parent / "data" / "ground_truth.csv"


def gen(doc):
    text, _ = chat(PROMPT.format(recipe=format_doc(doc)), temperature=0.7)
    return [(q, doc["id"]) for q in parse_json(text)["questions"]]


if __name__ == "__main__":
    docs = load_documents()
    with ThreadPoolExecutor(8) as ex:
        rows = [r for rs in tqdm(ex.map(gen, docs), total=len(docs)) for r in rs]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "id"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} questions to {OUT}")
