"""Offline enrichment and adaptive clustering for hierarchical RAG.

The enrichers here are intentionally local and deterministic. Replace or augment
extractive summaries with a governed LLM step when experimenting with production data.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from rag_lab.retrieval.hierarchical import build_representatives

_STOPWORDS = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "will", "can", "not", "you", "your", "our", "their", "they", "have", "has", "had", "into", "per", "all", "any", "its", "but", "who", "what", "when", "where", "how", "which", "shall", "should", "may", "must", "employee", "employees"}


def enrich_text(text: str, metadata: dict[str, Any] | None = None, keyword_count: int = 8) -> dict[str, Any]:
    """Extract lightweight keywords, entities and an extractive summary."""
    clean = " ".join(text.split())
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", clean.lower())
    counts = Counter(t for t in tokens if t not in _STOPWORDS)
    keywords = [word for word, _ in counts.most_common(keyword_count)]
    # A transparent heuristic baseline, not a substitute for a validated NER model.
    entities = sorted(set(re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text)))
    first_sentence = re.split(r"(?<=[.!?])\s+", clean, maxsplit=1)[0] if clean else ""
    return {
        "summary": first_sentence[:400],
        "keywords": keywords,
        "entities_heuristic": entities[:20],
        "topic_hint": keywords[0] if keywords else "general",
        "metadata": dict(metadata or {}),
    }


def cluster_vectors(embeddings: Sequence[Sequence[float]], max_clusters: int = 8, min_cluster_size: int = 2, random_state: int = 42) -> list[int]:
    """Choose a conservative cluster count and return deterministic cluster labels."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) == 0 or not np.isfinite(matrix).all():
        raise ValueError("embeddings must be a non-empty finite 2D matrix")
    if max_clusters < 1 or min_cluster_size < 1:
        raise ValueError("max_clusters and min_cluster_size must be positive")
    n_clusters = min(max_clusters, max(1, len(matrix) // min_cluster_size))
    if n_clusters == 1:
        return [0] * len(matrix)
    model = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state, n_init=10, batch_size=max(32, n_clusters * 3))
    return model.fit_predict(matrix).astype(int).tolist()


def create_hierarchy(chunks: Sequence[dict[str, Any]], embeddings: Sequence[Sequence[float]], max_clusters: int = 8, min_cluster_size: int = 2) -> dict[str, Any]:
    """Return serializable enriched chunks and cluster representatives."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have equal length")
    labels = cluster_vectors(embeddings, max_clusters=max_clusters, min_cluster_size=min_cluster_size)
    enriched = []
    for chunk in chunks:
        item = dict(chunk)
        item["enrichment"] = enrich_text(str(item.get("text", "")), item.get("metadata", {}))
        enriched.append(item)
    representatives = build_representatives(enriched, embeddings, labels)
    # Add human-readable cluster labels from the combined keyword evidence.
    by_id = {item["id"]: item for item in enriched}
    for rep in representatives:
        words = Counter()
        for child_id in rep["child_ids"]:
            words.update(by_id[child_id]["enrichment"]["keywords"])
        rep["keywords"] = [word for word, _ in words.most_common(8)]
        rep["label"] = ", ".join(rep["keywords"][:4]) or rep["label"]
    return {"schema_version": 1, "chunk_count": len(enriched), "cluster_count": len(representatives), "chunks": enriched, "representatives": representatives}
