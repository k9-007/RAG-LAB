"""Toy knowledge base + evaluation queries.

The corpus is themed around an "AI Companion" product (the hybrid example
from the article) plus some general RAG/engineering facts, so that the
different retrieval strategies have something interesting to chew on:

- plain factual recall      -> Vector RAG
- relationship / multi-hop  -> Knowledge Graph RAG
- vague queries             -> HyDE
- broad / thematic queries  -> RAPTOR
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    section: str = "body"


DOCUMENTS: List[Document] = [
    Document(
        "d1",
        "Vector RAG basics",
        "Vector RAG retrieves information using semantic similarity between "
        "embeddings. Text is converted into vectors so that semantically "
        "similar information lies close together. Retrieval returns the "
        "top-k most similar chunks using approximate nearest neighbour "
        "indexes for speed at scale.",
        section="overview",
    ),
    Document(
        "d2",
        "Chunking trade-offs",
        "Small chunks lose surrounding context while large chunks reduce "
        "retrieval precision. Choosing chunk size is a core tuning decision "
        "in any vector retrieval pipeline.",
        section="engineering",
    ),
    Document(
        "d3",
        "Knowledge Graph RAG",
        "Knowledge Graph RAG models information as entities and "
        "relationships instead of text similarity. The system traverses "
        "connections between entities, which supports multi-hop reasoning "
        "and detecting network patterns such as fraud rings.",
        section="overview",
    ),
    Document(
        "d4",
        "HyDE",
        "HyDE improves retrieval for short or ambiguous queries. It first "
        "generates a hypothetical answer with an LLM and then retrieves "
        "documents using that richer context, which improves recall on "
        "vague queries like a single keyword.",
        section="overview",
    ),
    Document(
        "d5",
        "RAPTOR hierarchy",
        "RAPTOR organises documents into hierarchical summaries so that "
        "retrieval can occur at multiple abstraction levels. Chunks are "
        "clustered and summarised recursively, enabling high level "
        "reasoning over very large corpora.",
        section="overview",
    ),
    Document(
        "d6",
        "CRAG validation",
        "CRAG, Corrective RAG, adds a retrieval validation step before "
        "answers are generated. If retrieved documents are weak, the system "
        "retrieves additional sources, improving robustness when internal "
        "documentation is outdated.",
        section="overview",
    ),
    Document(
        "d7",
        "Self-RAG reflection",
        "Self-RAG lets the model reflect on whether retrieval is necessary "
        "and verify that its answer is grounded in retrieved evidence. It "
        "uses multiple LLM passes to decide, generate, and self-check.",
        section="overview",
    ),
    Document(
        "d8",
        "Agentic RAG loops",
        "Agentic RAG performs multiple retrieval steps inside reasoning "
        "loops. It decomposes a query, retrieves information, analyses "
        "results, retrieves more sources, and finally synthesises an "
        "answer. Investment research assistants use this to combine "
        "earnings reports, analyst opinions, and macroeconomic data.",
        section="overview",
    ),
    Document(
        "d9",
        "AI companion memory",
        "An AI companion stores recent conversation memories as embeddings "
        "so it can recall past conversations through semantic similarity. "
        "Older logs are periodically summarised by an LLM before storage to "
        "compress memory and reduce noisy retrieval.",
        section="product",
    ),
    Document(
        "d10",
        "Companion relationship graph",
        "AI companions maintain a knowledge graph of relationships. For "
        "example the user likes hiking, the user is a friend of Rahul, and "
        "the user feels stressed about work. Graph retrieval enables "
        "multi-hop reasoning such as linking a work deadline to stress and "
        "a conversation about burnout.",
        section="product",
    ),
    Document(
        "d11",
        "Detector safety layer",
        "After retrieving memories, a detector system checks the generated "
        "response for persona consistency, hallucination risk, and "
        "behavioural alignment. It combines ideas from Agentic RAG, "
        "Self-RAG, and CRAG to trigger more retrieval or regenerate.",
        section="product",
    ),
    Document(
        "d12",
        "Embedding drift",
        "New embedding models often require re-embedding entire datasets, "
        "which can be expensive. This embedding drift is a recurring "
        "operational cost of vector retrieval systems.",
        section="engineering",
    ),
]


# (entity, relation, entity) triples for the Knowledge Graph backend.
TRIPLES: List[tuple[str, str, str]] = [
    ("User", "likes", "Hiking"),
    ("User", "friend_of", "Rahul"),
    ("User", "feels_stressed_about", "Work"),
    ("Work", "caused_by", "Deadline"),
    ("Deadline", "leads_to", "Stress"),
    ("Stress", "discussed_in", "BurnoutConversation"),
    ("Companion", "advised", "Meditation"),
    ("Meditation", "helps_with", "Stress"),
    ("User", "talked_about", "Restaurant"),
]


@dataclass
class EvalQuery:
    query: str
    relevant_doc_ids: List[str] = field(default_factory=list)
    note: str = ""


EVAL_QUERIES: List[EvalQuery] = [
    EvalQuery(
        "How does vector retrieval find similar documents?",
        ["d1", "d2"],
        "straightforward semantic recall",
    ),
    EvalQuery(
        "What is the downside of large chunks?",
        ["d2", "d1"],
        "precise factual lookup",
    ),
    EvalQuery(
        "API slow",
        ["d4", "d1"],
        "vague keyword query (HyDE should help)",
    ),
    EvalQuery(
        "How can a system reason over relationships between people?",
        ["d3", "d10"],
        "relational / graph query",
    ),
    EvalQuery(
        "How does an AI companion remember old conversations?",
        ["d9", "d5"],
        "product memory question",
    ),
    EvalQuery(
        "What happens after retrieving memories to keep responses safe?",
        ["d11", "d7"],
        "safety / detector question",
    ),
    EvalQuery(
        "Which approach checks answers are grounded in evidence?",
        ["d7", "d6"],
        "self-reflection question",
    ),
    EvalQuery(
        "How do agents combine many sources for research?",
        ["d8"],
        "agentic reasoning question",
    ),
]
