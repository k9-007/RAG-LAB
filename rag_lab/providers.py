"""Embedding and LLM providers.

Two backends are supported:

1. OpenAI  -> used automatically when OPENAI_API_KEY is set and the
   `openai` package is installed. Real embeddings + real generation.

2. Local   -> a deterministic, dependency-free fallback so the whole
   project runs offline (great for portfolio reviewers without keys).
   Embeddings use hashed character n-grams; the "LLM" is a small
   extractive/templated responder. It is not smart, but it is
   reproducible and lets every RAG pipeline run end to end.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import List

import numpy as np

_EMBED_DIM = 256


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


# --------------------------------------------------------------------------- #
# Local (offline) backend
# --------------------------------------------------------------------------- #
def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _local_embed(texts: List[str]) -> np.ndarray:
    """Hashed bag-of-(word + char-trigram) embedding.

    Deterministic and reasonably semantic for small corpora: shared words
    and subwords map to overlapping dimensions, so similar texts land close.
    """
    vectors = np.zeros((len(texts), _EMBED_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = _tokenize(text)
        features: List[str] = list(tokens)
        for tok in tokens:
            padded = f"#{tok}#"
            features += [padded[j : j + 3] for j in range(len(padded) - 2)]
        for feat in features:
            h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
            vectors[i, h % _EMBED_DIM] += 1.0
    return _l2_normalize(vectors)


def _local_generate(prompt: str, system: str | None = None) -> str:
    """Tiny templated responder.

    It echoes the most informative retrieved context so downstream
    evaluation (grounding / keyword overlap) is meaningful even offline.
    """
    context = ""
    m = re.search(r"CONTEXT:\n(.*?)\n\nQUESTION:", prompt, re.DOTALL)
    if m:
        context = m.group(1).strip()
    question = ""
    q = re.search(r"QUESTION:\s*(.*)", prompt, re.DOTALL)
    if q:
        question = q.group(1).strip().splitlines()[0]

    if not context:
        return f"I don't have retrieved context to answer: {question}"

    # Return the 2 context sentences most overlapping with the question.
    q_tokens = set(_tokenize(question))
    sentences = re.split(r"(?<=[.!?])\s+", context.replace("\n", " "))
    scored = sorted(
        sentences,
        key=lambda s: len(q_tokens & set(_tokenize(s))),
        reverse=True,
    )
    best = [s for s in scored if s.strip()][:2]
    return " ".join(best) if best else context[:300]


# --------------------------------------------------------------------------- #
# Public provider
# --------------------------------------------------------------------------- #
@dataclass
class Provider:
    """Unified access to embeddings + generation."""

    backend: str = "local"
    embed_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    _client: object | None = None

    @classmethod
    def auto(cls) -> "Provider":
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI  # noqa: F401

                return cls(backend="openai", _client=OpenAI())
            except Exception:
                pass
        return cls(backend="local")

    # -- embeddings --------------------------------------------------------- #
    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, _EMBED_DIM), dtype=np.float32)
        if self.backend == "openai":
            resp = self._client.embeddings.create(  # type: ignore[union-attr]
                model=self.embed_model, input=texts
            )
            vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
            return _l2_normalize(vecs)
        return _local_embed(texts)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    # -- generation --------------------------------------------------------- #
    def generate(self, prompt: str, system: str | None = None) -> str:
        if self.backend == "openai":
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            resp = self._client.chat.completions.create(  # type: ignore[union-attr]
                model=self.chat_model, messages=messages, temperature=0.0
            )
            return resp.choices[0].message.content or ""
        return _local_generate(prompt, system)
