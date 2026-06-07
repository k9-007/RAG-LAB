"""A minimal in-memory vector store with cosine similarity search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .providers import Provider


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    title: str = ""


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class VectorStore:
    """Stores chunks + embeddings and does brute-force cosine search.

    Brute force is fine for a teaching corpus; in production this is where
    an ANN index (FAISS, HNSW, pgvector) would live.
    """

    def __init__(self, provider: Provider):
        self.provider = provider
        self.chunks: List[Chunk] = []
        self._matrix: np.ndarray | None = None

    def add(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        embeddings = self.provider.embed([c.text for c in chunks])
        self.chunks.extend(chunks)
        self._matrix = (
            embeddings
            if self._matrix is None
            else np.vstack([self._matrix, embeddings])
        )

    def search(self, query: str, top_k: int = 4) -> List[ScoredChunk]:
        return self.search_vector(self.provider.embed_one(query), top_k)

    def search_vector(
        self, query_vec: np.ndarray, top_k: int = 4
    ) -> List[ScoredChunk]:
        if self._matrix is None or len(self.chunks) == 0:
            return []
        scores = self._matrix @ query_vec  # vectors are L2-normalized
        order = np.argsort(-scores)[:top_k]
        return [ScoredChunk(self.chunks[i], float(scores[i])) for i in order]
