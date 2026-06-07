"""Agentic RAG: multi-step retrieval inside a reasoning loop.

Answer = f(R1, R2, ... Rn). Decompose the query into sub-questions,
retrieve for each, accumulate evidence, then synthesise a final answer.
"""

from __future__ import annotations

import re
from typing import List

from ..corpus import Document
from ..vector_store import Chunk, ScoredChunk, VectorStore
from .base import RAGPipeline, RAGResult

DECOMPOSE_PROMPT = (
    "Break the question into 1-3 short sub-questions, one per line. "
    "If it is already simple, repeat it once.\n\n"
    "QUESTION: {question}\n\nSub-questions:"
)


class AgenticRAG(RAGPipeline):
    name = "Agentic RAG"
    description = "Query decomposition + iterative multi-step retrieval."

    def __init__(self, provider, max_steps: int = 3):
        super().__init__(provider)
        self.store = VectorStore(provider)
        self.max_steps = max_steps

    def index(self, documents: List[Document]) -> None:
        self.store.add(
            [Chunk(d.doc_id, d.doc_id, d.text, d.title) for d in documents]
        )

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        sub_questions = self._decompose(question)
        trace = [f"decomposed into {len(sub_questions)} sub-question(s)"]
        llm_calls = 1  # decomposition

        gathered: List[ScoredChunk] = []
        seen: set[str] = set()
        for sub in sub_questions[: self.max_steps]:
            for sc in self.store.search(sub, top_k=2):
                if sc.chunk.doc_id not in seen:
                    seen.add(sc.chunk.doc_id)
                    gathered.append(sc)
            trace.append(f"retrieved for sub-question: {sub[:50]}")

        gathered.sort(key=lambda s: s.score, reverse=True)
        gathered = gathered[: max(top_k, 4)]

        answer = self._generate(question, gathered)
        llm_calls += 1
        return RAGResult(
            answer=answer, retrieved=gathered, llm_calls=llm_calls, trace=trace
        )

    def _decompose(self, question: str) -> List[str]:
        raw = self.provider.generate(DECOMPOSE_PROMPT.format(question=question))
        subs = [
            re.sub(r"^[\-\d\.\)\s]+", "", line).strip()
            for line in raw.splitlines()
            if line.strip()
        ]
        subs = [s for s in subs if len(s) > 3]
        return subs or [question]
