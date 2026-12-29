"""Retrieval strategies: text (BM25-like), vector (LSA) and hybrid (RRF)."""

# evaluation/evaluate_retrieval.py: hand-tuned field boosts lowered MRR (0.909 -> 0.824),
# so plain (unboosted) text search is used.
BOOST = {}


def text_search(idx, query, k=5, boost=None):
    return idx.text_index.search(query, boost_dict=boost if boost is not None else BOOST, num_results=k)


def vector_search(idx, query, k=5):
    return idx.vector_index.search(idx.embed(query), num_results=k)


def hybrid_search(idx, query, k=5, rrf_k=60, depth=20):
    """Reciprocal Rank Fusion of text and vector results."""
    scores = {}
    for results in (text_search(idx, query, depth), vector_search(idx, query, depth)):
        for rank, doc in enumerate(results):
            scores[doc["id"]] = scores.get(doc["id"], 0) + 1 / (rrf_k + rank + 1)
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [idx.by_id[i] for i in best]


SEARCHERS = {"text": text_search, "vector": vector_search, "hybrid": hybrid_search}
