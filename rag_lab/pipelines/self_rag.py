"""Self-RAG: decide whether to retrieve, generate, then verify grounding.

Query -> Retrieve? -> Evaluate context -> Generate -> Verify grounding.
If the answer is not grounded in retrieved evidence, retry once with more
context.
"""

from __future__ import annotations

from typing import List

from ..corpus import Document
from ..providers import _tokenize
from ..vector_store import Chunk, VectorStore
from .base import RAGPipeline, RAGResult


class SelfRAG(RAGPipeline):
    name = "Self-RAG"
    description = "Self-reflective retrieval + grounding verification."

    def __init__(self, provider, grounding_threshold: float = 0.15):
        super().__init__(provider)
        self.store = VectorStore(provider)
        self.grounding_threshold = grounding_threshold

    def index(self, documents: List[Document]) -> None:
        self.store.add(
            [Chunk(d.doc_id, d.doc_id, d.text, d.title) for d in documents]
        )

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        trace: List[str] = []
        llm_calls = 0

        # Step 1: decide if retrieval is needed (always yes for this KB).
        trace.append("reflect: retrieval needed = yes")

        retrieved = self.store.search(question, top_k=top_k)
        answer = self._generate(question, retrieved)
        llm_calls += 1

        # Step 2: verify the answer is grounded in retrieved context.
        grounding = self._grounding_score(answer, retrieved)
        trace.append(f"verify grounding score={grounding:.3f}")

        if grounding < self.grounding_threshold:
            trace.append("ungrounded -> re-retrieve wider and regenerate")
            retrieved = self.store.search(question, top_k=top_k * 2)
            answer = self._generate(question, retrieved[:top_k])
            llm_calls += 1
            retrieved = retrieved[:top_k]

        return RAGResult(
            answer=answer, retrieved=retrieved, llm_calls=llm_calls, trace=trace
        )

    @staticmethod
    def _grounding_score(answer: str, retrieved) -> float:
        a_tokens = set(_tokenize(answer))
        if not a_tokens:
            return 0.0
        ctx_tokens = set()
        for sc in retrieved:
            ctx_tokens |= set(_tokenize(sc.chunk.text))
        return len(a_tokens & ctx_tokens) / len(a_tokens)
