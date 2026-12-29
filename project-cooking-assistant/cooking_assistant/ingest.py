"""Ingestion: load recipes.csv and build a text index and a vector index.

Vectors come from TF-IDF + truncated SVD (latent semantic analysis), so the
project needs no embedding API and runs fully offline.
"""

import os
from pathlib import Path

import minsearch
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

DATA_PATH = Path(os.getenv("DATA_PATH", Path(__file__).parent.parent / "data" / "recipes.csv"))

TEXT_FIELDS = ["dish", "cuisine", "meal_type", "main_ingredients", "difficulty", "steps", "tips"]


def load_documents(path=DATA_PATH):
    df = pd.read_csv(path)
    df["id"] = df["id"].astype(str)
    return df.to_dict(orient="records")


def doc_to_text(doc):
    return " ".join(str(doc[f]) for f in TEXT_FIELDS)


class Indexes:
    def __init__(self, documents):
        self.documents = documents
        self.by_id = {d["id"]: d for d in documents}

        self.text_index = minsearch.Index(text_fields=TEXT_FIELDS, keyword_fields=["id"])
        self.text_index.fit(documents)

        self.embedder = make_pipeline(
            TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True),
            TruncatedSVD(n_components=40, random_state=1),
        )
        vectors = self.embedder.fit_transform([doc_to_text(d) for d in documents])
        self.vector_index = minsearch.VectorSearch(keyword_fields=["id"])
        self.vector_index.fit(self._normalize(vectors), documents)

    @staticmethod
    def _normalize(v):
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-10)

    def embed(self, text):
        return self._normalize(self.embedder.transform([text]))[0]


def load_indexes():
    docs = load_documents()
    print(f"Indexed {len(docs)} recipes from {DATA_PATH}")
    return Indexes(docs)


if __name__ == "__main__":
    load_indexes()
