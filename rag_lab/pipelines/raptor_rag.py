"""RAPTOR: cluster chunks, summarise clusters, index both levels.

S_{n+1} = summarize(cluster(S_n))

We build a 2-level tree: leaves (original chunks) + cluster summaries.
Retrieval searches across both levels so the system can answer both
specific and broad/thematic questions.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from ..corpus import Document
from ..vector_store import Chunk, VectorStore
from .base import RAGPipeline, RAGResult

SUMMARY_PROMPT = (
    "Summarise the following related notes into one concise paragraph "
    "capturing the shared theme.\n\nNOTES:\n{notes}\n\nSummary:"
)


class RaptorRAG(RAGPipeline):
    name = "RAPTOR"
    description = "Hierarchical cluster summaries for multi-level retrieval."

    def __init__(self, provider, n_clusters: int = 3):
        super().__init__(provider)
        self.store = VectorStore(provider)
        self.n_clusters = n_clusters

    def index(self, documents: List[Document]) -> None:
        leaves = [Chunk(d.doc_id, d.doc_id, d.text, d.title) for d in documents]
        self.store.add(leaves)

        embeddings = self.provider.embed([d.text for d in documents])
        k = min(self.n_clusters, len(documents))
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(embeddings)

        summaries: List[Chunk] = []
        for cluster_id in range(k):
            members = [
                documents[i] for i in range(len(documents)) if labels[i] == cluster_id
            ]
            if not members:
                continue
            notes = "\n".join(f"- {m.text}" for m in members)
            summary_text = self.provider.generate(
                SUMMARY_PROMPT.format(notes=notes)
            )
            member_ids = ",".join(m.doc_id for m in members)
            summaries.append(
                Chunk(
                    chunk_id=f"summary_{cluster_id}",
                    doc_id=f"summary[{member_ids}]",
                    text=f"(cluster summary) {summary_text}",
                    title="cluster summary",
                )
            )
        self.store.add(summaries)

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        retrieved = self.store.search(question, top_k=top_k)
        answer = self._generate(question, retrieved)
        return RAGResult(
            answer=answer,
            retrieved=retrieved,
            llm_calls=1,
            trace=["searched leaves + cluster summaries"],
        )
