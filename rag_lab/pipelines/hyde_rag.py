"""HyDE: generate a hypothetical answer, then retrieve with it.

q' = LLM(q); retrieve using embedding of q' instead of q. Helps short or
ambiguous queries by enriching them before search.
"""

from __future__ import annotations

from typing import List

from ..corpus import Document
from ..vector_store import Chunk, VectorStore
from .base import RAGPipeline, RAGResult

HYDE_PROMPT = (
    "Write a short, plausible paragraph that could answer the question "
    "below. It is fine to guess; this draft is only used to improve search.\n\n"
    "QUESTION:\n{question}\n\nDraft answer:"
)


class HyDERAG(RAGPipeline):
    name = "HyDE"
    description = "Hypothetical Document Embeddings for vague queries."

    def __init__(self, provider):
        super().__init__(provider)
        self.store = VectorStore(provider)

    def index(self, documents: List[Document]) -> None:
        self.store.add(
            [Chunk(d.doc_id, d.doc_id, d.text, d.title) for d in documents]
        )

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        hypothetical = self.provider.generate(
            HYDE_PROMPT.format(question=question)
        )
        # Search with original query + hypothetical answer combined.
        enriched = f"{question}. {hypothetical}"
        retrieved = self.store.search(enriched, top_k=top_k)
        answer = self._generate(question, retrieved)
        return RAGResult(
            answer=answer,
            retrieved=retrieved,
            llm_calls=2,
            trace=[
                "generated hypothetical answer",
                "retrieved with hypothetical embedding",
            ],
        )
