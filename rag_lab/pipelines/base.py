"""Base classes shared by every RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from ..corpus import Document
from ..providers import Provider
from ..vector_store import ScoredChunk

PROMPT_TEMPLATE = (
    "Answer the question using only the context below.\n\n"
    "CONTEXT:\n{context}\n\n"
    "QUESTION:\n{question}\n\n"
    "Answer:"
)


@dataclass
class RAGResult:
    """Everything a pipeline returns for one query."""

    answer: str
    retrieved: List[ScoredChunk]
    llm_calls: int = 0
    trace: List[str] = field(default_factory=list)

    @property
    def retrieved_doc_ids(self) -> List[str]:
        seen: List[str] = []
        for sc in self.retrieved:
            if sc.chunk.doc_id not in seen:
                seen.append(sc.chunk.doc_id)
        return seen


class RAGPipeline:
    """Common interface. Each architecture overrides `query`."""

    name: str = "base"
    description: str = ""

    def __init__(self, provider: Provider):
        self.provider = provider

    def index(self, documents: List[Document]) -> None:  # noqa: D401
        """Build any indexes needed. Override as required."""

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        raise NotImplementedError

    # -- helpers shared by subclasses -------------------------------------- #
    def _build_context(self, retrieved: List[ScoredChunk]) -> str:
        return "\n".join(
            f"[{sc.chunk.doc_id}] {sc.chunk.text}" for sc in retrieved
        )

    def _generate(self, question: str, retrieved: List[ScoredChunk]) -> str:
        prompt = PROMPT_TEMPLATE.format(
            context=self._build_context(retrieved), question=question
        )
        return self.provider.generate(prompt)
