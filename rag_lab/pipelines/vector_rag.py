"""Vector RAG: the classic embed -> store -> similarity-search pipeline."""

from __future__ import annotations

from typing import List

from ..corpus import Document
from ..vector_store import Chunk, VectorStore
from .base import RAGPipeline, RAGResult


class VectorRAG(RAGPipeline):
    name = "Vector RAG"
    description = "Semantic similarity over embeddings (the baseline)."

    def __init__(self, provider):
        super().__init__(provider)
        self.store = VectorStore(provider)

    def index(self, documents: List[Document]) -> None:
        chunks = [
            Chunk(chunk_id=d.doc_id, doc_id=d.doc_id, text=d.text, title=d.title)
            for d in documents
        ]
        self.store.add(chunks)

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        retrieved = self.store.search(question, top_k=top_k)
        answer = self._generate(question, retrieved)
        return RAGResult(
            answer=answer,
            retrieved=retrieved,
            llm_calls=1,
            trace=[f"vector search top_k={top_k}"],
        )
