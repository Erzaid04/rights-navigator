"""
Retrieval layer for the Rights Navigator.

Embeds data/corpus.json with a sentence-transformers model, caches the
embeddings to disk so startup is instant after the first run, and does
simple cosine-similarity top-k search. No FAISS — with a few dozen
knowledge-base entries, plain numpy is faster to set up, easier to debug
under hackathon time pressure, and just as fast at this scale.
"""

import json
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BASE_DIR / "data" / "corpus.json"
EMBEDDING_CACHE_PATH = BASE_DIR / "data" / "corpus_embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"  # small + fast, good enough for short legal snippets


class Retriever:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)
        self.corpus = self._load_corpus()
        self.embeddings = self._load_or_build_embeddings()

    def _load_corpus(self) -> list[dict]:
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_or_build_embeddings(self) -> np.ndarray:
        texts = [f"{d['title']}. {d['text']}" for d in self.corpus]

        if EMBEDDING_CACHE_PATH.exists():
            cached = np.load(EMBEDDING_CACHE_PATH)
            if cached.shape[0] == len(texts):
                return cached

        embeddings = self.model.encode(texts, normalize_embeddings=True)
        np.save(EMBEDDING_CACHE_PATH, embeddings)
        return embeddings

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Return the top_k most relevant corpus entries for a query, each
        with a similarity score attached."""
        query_vec = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ query_vec  # cosine similarity (vectors are normalized)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            entry = dict(self.corpus[int(idx)])
            entry["score"] = float(scores[idx])
            results.append(entry)
        return results


# Loaded once at app startup (see app/main.py) so requests don't re-load the model.
_retriever_instance: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = Retriever()
    return _retriever_instance
