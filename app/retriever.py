"""
Retrieval layer for the Rights Navigator.

Two interchangeable backends, chosen via the RETRIEVER_BACKEND env var:

  - "embeddings" (default) — sentence-transformers neural embeddings.
    Better semantic matching (catches paraphrases), but torch + the model
    need a few hundred MB of RAM. Fine on your own machine.

  - "tfidf" — scikit-learn TF-IDF + cosine similarity. No torch, a few
    MB of RAM. Weaker on pure paraphrases but works well on keyword-rich
    queries ("security deposit", "RTI", "landlord won't repair"), which
    covers most of what people actually type. Use this for Render's free
    tier (512MB cap) — sentence-transformers' torch runtime alone can
    exceed that on a small instance.

Set RETRIEVER_BACKEND=tfidf in the deployed environment (already wired
into Dockerfile/render.yaml). Locally, no env var needed — it defaults
to the more accurate embeddings backend.
"""

import json
import os
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BASE_DIR / "data" / "corpus.json"
EMBEDDING_CACHE_PATH = BASE_DIR / "data" / "corpus_embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"  # small + fast, good enough for short legal snippets

BACKEND = os.environ.get("RETRIEVER_BACKEND", "embeddings").lower()


def _load_corpus() -> list[dict]:
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class EmbeddingRetriever:
    """Neural embedding search via sentence-transformers. More accurate,
    heavier on memory — intended for local dev."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # imported lazily so the
        # tfidf backend never has to import torch at all

        self.model = SentenceTransformer(MODEL_NAME)
        self.corpus = _load_corpus()
        self.embeddings = self._load_or_build_embeddings()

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
        query_vec = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.embeddings @ query_vec  # cosine similarity (vectors are normalized)
        return _top_k_results(self.corpus, scores, top_k)


class TfidfRetriever:
    """TF-IDF + cosine similarity via scikit-learn. No neural model, no
    torch — fits comfortably in a 512MB instance. Intended for the
    deployed build."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.corpus = _load_corpus()
        texts = [f"{d['title']}. {d['text']}" for d in self.corpus]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(texts)  # sparse, tiny memory footprint

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        query_vec = self.vectorizer.transform([query])
        # cosine similarity between a sparse query vector and the sparse corpus matrix
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        norms = np.sqrt(self.matrix.multiply(self.matrix).sum(axis=1)).A.ravel()
        query_norm = np.sqrt((query_vec.multiply(query_vec)).sum())
        denom = norms * (query_norm if query_norm > 0 else 1.0)
        denom[denom == 0] = 1.0
        scores = scores / denom
        return _top_k_results(self.corpus, scores, top_k)


def _top_k_results(corpus: list[dict], scores: np.ndarray, top_k: int) -> list[dict]:
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        entry = dict(corpus[int(idx)])
        entry["score"] = float(scores[idx])
        results.append(entry)
    return results


# Loaded once at app startup (see app/main.py) so requests don't re-load the model.
_retriever_instance = None


def get_retriever():
    global _retriever_instance
    if _retriever_instance is None:
        if BACKEND == "tfidf":
            _retriever_instance = TfidfRetriever()
        else:
            _retriever_instance = EmbeddingRetriever()
    return _retriever_instance
