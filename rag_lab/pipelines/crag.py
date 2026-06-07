"""CRAG (Corrective RAG): validate retrieval before generating.

score = f(query, retrieved_docs); if weak -> retrieve more / wider, then
generate. Here the validator is a cheap relevance score on the top hit.
"""

from __future__ import annotations

from typing import List

from ..corpus import Document
from ..vector_store import Chunk, VectorStore
from .base import RAGPipeline, RAGResult


class CRAG(RAGPipeline):
    name = "CRAG"
    description = "Adds a relevance-validation + corrective re-retrieval step."

    def __init__(self, provider, threshold: float = 0.25):
        super().__init__(provider)
        self.store = VectorStore(provider)
        self.threshold = threshold

    def index(self, documents: List[Document]) -> None:
        self.store.add(
            [Chunk(d.doc_id, d.doc_id, d.text, d.title) for d in documents]
        )

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        retrieved = self.store.search(question, top_k=top_k)
        trace = [f"initial retrieval (best score={_best(retrieved):.3f})"]

        if _best(retrieved) < self.threshold:
            # Corrective action: widen the search to recover more candidates.
            trace.append("retrieval weak -> corrective wider retrieval")
            retrieved = self.store.search(question, top_k=top_k * 2)
        else:
            trace.append("retrieval confident -> proceed")

        answer = self._generate(question, retrieved[:top_k])
        return RAGResult(
            answer=answer,
            retrieved=retrieved[:top_k],
            llm_calls=1,
            trace=trace,
        )


def _best(retrieved) -> float:
    return retrieved[0].score if retrieved else 0.0
