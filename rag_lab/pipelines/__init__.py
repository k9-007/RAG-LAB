"""Retrieval pipelines for each RAG architecture in the article."""

from .base import RAGPipeline, RAGResult
from .vector_rag import VectorRAG
from .hyde_rag import HyDERAG
from .raptor_rag import RaptorRAG
from .crag import CRAG
from .self_rag import SelfRAG
from .graph_rag import KnowledgeGraphRAG
from .agentic_rag import AgenticRAG

ALL_PIPELINES = [
    VectorRAG,
    HyDERAG,
    RaptorRAG,
    CRAG,
    SelfRAG,
    KnowledgeGraphRAG,
    AgenticRAG,
]

__all__ = [
    "RAGPipeline",
    "RAGResult",
    "VectorRAG",
    "HyDERAG",
    "RaptorRAG",
    "CRAG",
    "SelfRAG",
    "KnowledgeGraphRAG",
    "AgenticRAG",
    "ALL_PIPELINES",
]
