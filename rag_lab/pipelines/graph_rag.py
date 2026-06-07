"""Knowledge Graph RAG: traverse entities/relationships, not text similarity.

G = (V, E). We build a graph from triples, find entities mentioned in the
query, do a multi-hop neighbourhood traversal, and ground the answer in
both the graph paths and the documents that mention those entities.
"""

from __future__ import annotations

from typing import List

import networkx as nx

from ..corpus import TRIPLES, Document
from ..vector_store import Chunk, ScoredChunk, VectorStore
from .base import RAGPipeline, RAGResult


class KnowledgeGraphRAG(RAGPipeline):
    name = "Knowledge Graph RAG"
    description = "Entity/relationship traversal for multi-hop reasoning."

    def __init__(self, provider, hops: int = 2):
        super().__init__(provider)
        self.graph = nx.DiGraph()
        self.hops = hops
        self.store = VectorStore(provider)  # to back paths with source docs
        self._docs: List[Document] = []

    def index(self, documents: List[Document]) -> None:
        self._docs = documents
        self.store.add(
            [Chunk(d.doc_id, d.doc_id, d.text, d.title) for d in documents]
        )
        for head, rel, tail in TRIPLES:
            self.graph.add_edge(head, tail, relation=rel)

    def query(self, question: str, top_k: int = 4) -> RAGResult:
        q_lower = question.lower()
        seeds = [n for n in self.graph.nodes if n.lower() in q_lower]
        trace = [f"entities in query: {seeds or 'none -> fallback to vector'}"]

        if not seeds:
            retrieved = self.store.search(question, top_k=top_k)
            answer = self._generate(question, retrieved)
            return RAGResult(answer, retrieved, llm_calls=1, trace=trace)

        paths = self._traverse(seeds)
        trace.append(f"traversed {len(paths)} relationship paths")

        # Ground graph facts with supporting documents.
        graph_text = "; ".join(paths)
        retrieved = self.store.search(graph_text or question, top_k=top_k)
        graph_chunk = ScoredChunk(
            Chunk("graph", "graph", f"Graph facts: {graph_text}", "graph"), 1.0
        )
        retrieved = [graph_chunk] + retrieved[: top_k - 1]
        answer = self._generate(question, retrieved)
        return RAGResult(answer, retrieved, llm_calls=1, trace=trace)

    def _traverse(self, seeds: List[str]) -> List[str]:
        paths: List[str] = []
        for seed in seeds:
            frontier = [seed]
            for _ in range(self.hops):
                nxt: List[str] = []
                for node in frontier:
                    for neighbour in self.graph.successors(node):
                        rel = self.graph[node][neighbour]["relation"]
                        paths.append(f"{node} -{rel}-> {neighbour}")
                        nxt.append(neighbour)
                frontier = nxt
        return list(dict.fromkeys(paths))
