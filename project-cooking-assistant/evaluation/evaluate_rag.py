"""LLM-as-a-judge evaluation of the full RAG answer for several configurations."""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from cooking_assistant import rag
from cooking_assistant.ingest import load_indexes

SAMPLE = pd.read_csv("data/ground_truth.csv", dtype={"id": str}).sample(50, random_state=1)
idx = load_indexes()

CONFIGS = {
    "basic prompt": dict(prompt="basic", use_rewrite=False),
    "structured prompt": dict(prompt="structured", use_rewrite=False),
    "structured + rewrite + rerank": dict(prompt="structured", use_rewrite=True, use_rerank=True),
}


def run(args):
    q, cfg = args
    r = rag.answer(idx, q, **cfg)
    rel, _ = rag.judge(q, r["answer"])
    return rel, r["cost"], r["response_time"]


if __name__ == "__main__":
    rows = {}
    for name, cfg in CONFIGS.items():
        with ThreadPoolExecutor(8) as ex:
            res = list(tqdm(ex.map(run, [(q, cfg) for q in SAMPLE.question]), total=len(SAMPLE), desc=name))
        rels = pd.Series([r[0] for r in res])
        rows[name] = {**rels.value_counts(normalize=True).round(2).to_dict(),
                      "avg_cost_usd": round(sum(r[1] for r in res) / len(res), 5),
                      "avg_time_s": round(sum(r[2] for r in res) / len(res), 1)}
    print(pd.DataFrame(rows).T.fillna(0).to_markdown())
