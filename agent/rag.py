"""A small TF-IDF retriever over the CRM knowledge base.

Deliberately not a vector-DB/embeddings setup — for a knowledge base this
size (a handful of policy docs), TF-IDF is faster to stand up, needs no
external embedding calls, and is easy to reason about. The retriever
interface (`Retriever.query`) is what a swap to a real vector store
(pgvector, Pinecone, etc.) would implement against, for when the knowledge
base grows past what TF-IDF handles well.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    source: str
    text: str
    score: float


class Retriever:
    def __init__(self, knowledge_dir: str):
        self.knowledge_dir = knowledge_dir
        self._sources: list[str] = []
        self._texts: list[str] = []
        for path in sorted(glob.glob(os.path.join(knowledge_dir, "*.md"))):
            with open(path, encoding="utf-8") as f:
                self._sources.append(os.path.basename(path))
                self._texts.append(f.read())

        if not self._texts:
            raise ValueError(f"No knowledge documents found in {knowledge_dir}")

        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._texts)

    def query(self, text: str, top_k: int = 2, min_score: float = 0.05) -> list[RetrievedChunk]:
        query_vec = self._vectorizer.transform([text])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        ranked = sorted(
            zip(self._sources, self._texts, scores), key=lambda t: t[2], reverse=True
        )
        return [
            RetrievedChunk(source=src, text=txt, score=float(score))
            for src, txt, score in ranked[:top_k]
            if score >= min_score
        ]
