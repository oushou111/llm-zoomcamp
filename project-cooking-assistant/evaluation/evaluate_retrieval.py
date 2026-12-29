"""Compare retrieval approaches with Hit Rate and MRR on the ground truth."""

import pandas as pd

from cooking_assistant.ingest import load_indexes
from cooking_assistant.search import hybrid_search, text_search, vector_search

GT = pd.read_csv("data/ground_truth.csv", dtype={"id": str}).to_dict(orient="records")
idx = load_indexes()

NO_BOOST = {}


def evaluate(fn):
    hits, rr = 0, 0.0
    for row in GT:
        ids = [d["id"] for d in fn(row["question"])]
        if row["id"] in ids:
            hits += 1
            rr += 1 / (ids.index(row["id"]) + 1)
    return {"hit_rate": hits / len(GT), "mrr": rr / len(GT)}


approaches = {
    "text (no boost)": lambda q: text_search(idx, q, 5, NO_BOOST),
    "text (boosted)": lambda q: text_search(idx, q, 5),
    "vector (LSA)": lambda q: vector_search(idx, q, 5),
    "hybrid (RRF)": lambda q: hybrid_search(idx, q, 5),
}

if __name__ == "__main__":
    res = pd.DataFrame({name: evaluate(fn) for name, fn in approaches.items()}).T
    print(f"{len(GT)} questions, top-5\n")
    print(res.round(3).to_markdown())
