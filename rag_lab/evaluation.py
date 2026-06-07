"""Retrieval + answer evaluation across all pipelines.

Metrics:
- Hit@k     : did any relevant doc appear in the retrieved set?
- Precision : fraction of retrieved docs that are relevant.
- Recall    : fraction of relevant docs that were retrieved.
- MRR       : mean reciprocal rank of the first relevant doc.
- Grounding : token overlap between the answer and retrieved context
              (a cheap, key-free proxy for "is the answer supported?").
- LLM calls : average number of model calls per query (cost proxy).
- Latency   : average wall-clock seconds per query.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Type

from .corpus import DOCUMENTS, EVAL_QUERIES, Document, EvalQuery
from .pipelines.base import RAGPipeline, RAGResult
from .providers import Provider, _tokenize


@dataclass
class QueryScore:
    query: str
    hit: float
    precision: float
    recall: float
    rr: float
    grounding: float
    llm_calls: int
    latency: float
    retrieved_ids: List[str]


@dataclass
class PipelineReport:
    name: str
    per_query: List[QueryScore] = field(default_factory=list)

    def _avg(self, attr: str) -> float:
        return mean(getattr(q, attr) for q in self.per_query) if self.per_query else 0.0

    @property
    def summary(self) -> Dict[str, float]:
        return {
            "Hit@k": self._avg("hit"),
            "Precision": self._avg("precision"),
            "Recall": self._avg("recall"),
            "MRR": self._avg("rr"),
            "Grounding": self._avg("grounding"),
            "LLM calls": self._avg("llm_calls"),
            "Latency (s)": self._avg("latency"),
        }


def _grounding(answer: str, retrieved) -> float:
    a = set(_tokenize(answer))
    if not a:
        return 0.0
    ctx = set()
    for sc in retrieved:
        ctx |= set(_tokenize(sc.chunk.text))
    return len(a & ctx) / len(a)


def score_query(eq: EvalQuery, result: RAGResult, latency: float, top_k: int) -> QueryScore:
    retrieved_ids = result.retrieved_doc_ids[:top_k]
    relevant = set(eq.relevant_doc_ids)
    hits = [d for d in retrieved_ids if d in relevant]

    precision = len(hits) / len(retrieved_ids) if retrieved_ids else 0.0
    recall = len(set(hits)) / len(relevant) if relevant else 0.0
    rr = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            rr = 1.0 / rank
            break

    return QueryScore(
        query=eq.query,
        hit=1.0 if hits else 0.0,
        precision=precision,
        recall=recall,
        rr=rr,
        grounding=_grounding(result.answer, result.retrieved),
        llm_calls=result.llm_calls,
        latency=latency,
        retrieved_ids=retrieved_ids,
    )


def evaluate_pipeline(
    pipeline_cls: Type[RAGPipeline],
    provider: Provider,
    documents: List[Document] | None = None,
    queries: List[EvalQuery] | None = None,
    top_k: int = 4,
) -> PipelineReport:
    documents = documents or DOCUMENTS
    queries = queries or EVAL_QUERIES

    pipeline = pipeline_cls(provider)
    pipeline.index(documents)

    report = PipelineReport(name=pipeline.name)
    for eq in queries:
        start = time.perf_counter()
        result = pipeline.query(eq.query, top_k=top_k)
        latency = time.perf_counter() - start
        report.per_query.append(score_query(eq, result, latency, top_k))
    return report


def evaluate_all(
    pipeline_classes: List[Type[RAGPipeline]],
    provider: Provider,
    top_k: int = 4,
) -> List[PipelineReport]:
    return [
        evaluate_pipeline(cls, provider, top_k=top_k) for cls in pipeline_classes
    ]
