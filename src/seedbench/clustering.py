"""Deterministic embedding/TF-IDF and similarity/cluster functions.

Embedding choice (frozen for pilot, documented per EXPERIMENT_1.md §3):
a deterministic TF-IDF baseline over normalized text (no external embedding
service, no arm-dependent preprocessing). Vocabulary is sorted, sublinear TF,
smooth IDF; identical inputs always yield identical vectors. All fit artifacts
are hash-verified so evaluation clustering can be reproduced.

This module is shared by E's selection novelty and the evaluation-side
clustering; evaluation uses the same frozen metric for every arm.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

STOPWORDS = frozenset("""
a an and are as at be but by for from has have if in into is it its of on or
that the this to was will with not can could should would may might do does
did than then there their them they us we you your
""".split())


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in normalize_text(text).split() if t not in STOPWORDS]


class TfidfVectorizer:
    """Frozen deterministic TF-IDF; fit once, transform many."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, texts: Sequence[str]) -> "TfidfVectorizer":
        docs = [tokenize(t) for t in texts]
        terms: set[str] = set()
        for doc in docs:
            terms.update(doc)
        # deterministic sorted vocabulary
        self.vocab = {t: i for i, t in enumerate(sorted(terms))}
        n = len(docs)
        df = np.zeros(len(self.vocab))
        for doc in docs:
            for term in set(doc):
                if term in self.vocab:
                    df[self.vocab[term]] += 1
        self.idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            vec = np.zeros(len(self.vocab))
            tokens = tokenize(text)
            for term in tokens:
                idx = self.vocab.get(term)
                if idx is not None:
                    vec[idx] += 1.0
            if tokens:
                pos = vec > 0
                vec[pos] = 1.0 + np.log(vec[pos])  # sublinear tf
            vec = vec * self.idf
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors) if vectors else np.zeros((0, len(self.vocab)))

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)

    def fingerprint(self) -> str:
        payload = json.dumps({"vocab": self.vocab,
                              "idf": [round(float(x), 6) for x in self.idf]},
                             sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def seed_text(seed_body: dict) -> str:
    """Canonical text representation of a seed for embedding/clustering."""
    parts = [seed_body.get("title", ""), seed_body.get("goal", ""),
             seed_body.get("context", "")]
    for role in seed_body.get("roles", []):
        parts.append(role.get("occupation", ""))
        parts.append(role.get("responsibilities", ""))
    for dep in seed_body.get("dependencies", []):
        parts.append(dep.get("handoff", ""))
        parts.append(dep.get("why_required", ""))
    parts.extend(seed_body.get("terminal_modalities", []))
    parts.extend(seed_body.get("deliverables", []))
    parts.extend(seed_body.get("success_criteria", []))
    return normalize_text(" ".join(p for p in parts if p))


def cosine_matrix(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    return (embeddings / safe) @ (embeddings / safe).T


def greedy_cluster(embeddings: np.ndarray, threshold: float) -> list[int]:
    """Deterministic greedy clustering: first cluster with cosine >= threshold."""
    sims = cosine_matrix(embeddings)
    labels: list[int] = []
    centroids: list[np.ndarray] = []
    for i in range(len(embeddings)):
        assigned = -1
        for c, centroid in enumerate(centroids):
            if norms_safe(embeddings[i]) @ norms_safe(centroid) >= threshold:
                assigned = c
                break
        if assigned == -1:
            assigned = len(centroids)
            centroids.append(embeddings[i].copy())
        labels.append(assigned)
    return labels


def norms_safe(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def novelty_vs_selected(embedding: np.ndarray,
                        selected: list[np.ndarray]) -> float:
    """1 - max cosine similarity to already-selected embeddings; empty -> 1."""
    if not selected:
        return 1.0
    stack = np.vstack([np.stack(selected), embedding[None, :]])
    sims = cosine_matrix(stack)
    max_sim = float(sims[-1, :-1].max())
    return float(max(0.0, min(1.0, 1.0 - max_sim)))


def save_fingerprint(path: Path, vectorizer: TfidfVectorizer,
                     threshold: float) -> None:
    path.write_text(json.dumps({"tfidf_fingerprint": vectorizer.fingerprint(),
                                "cluster_threshold": threshold}, indent=2))


def cluster_counts(labels: Sequence[int]) -> dict[str, int]:
    return {"clusters": len(set(labels)), "sizes": dict(
        map(tuple, sorted(
            (str(k), sum(1 for x in labels if x == k)) for k in set(labels))))}