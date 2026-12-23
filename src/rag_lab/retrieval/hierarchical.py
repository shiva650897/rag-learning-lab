"""Small hierarchical retrieval primitives; no external API calls."""
from collections import defaultdict
from typing import Any, Iterable, Sequence
import numpy as np


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def build_representatives(chunks: Sequence[dict[str, Any]], embeddings: Sequence[Sequence[float]], cluster_ids: Sequence[int]) -> list[dict[str, Any]]:
    """Build centroid representatives while retaining original child IDs."""
    vectors = np.asarray(embeddings, dtype=np.float32)
    if len(chunks) != len(vectors) or len(chunks) != len(cluster_ids):
        raise ValueError("chunks, embeddings and cluster_ids must have equal length")
    if not chunks:
        return []
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("embeddings must be a finite 2D matrix")
    if any("id" not in c or "text" not in c for c in chunks):
        raise ValueError("each chunk requires id and text")
    groups: dict[int, list[int]] = defaultdict(list)
    for i, cluster_id in enumerate(cluster_ids):
        groups[int(cluster_id)].append(i)
    result = []
    for cluster_id, indices in sorted(groups.items()):
        centroid = _normalise(vectors[indices].mean(axis=0, keepdims=True))[0]
        result.append({"id": f"cluster-{cluster_id}", "cluster_id": cluster_id,
            "label": " ".join(chunks[indices[0]]["text"].strip().split()[:18]),
            "child_ids": [str(chunks[i]["id"]) for i in indices],
            "embedding": centroid.tolist(), "chunk_count": len(indices)})
    return result


def route_to_representatives(query_embedding: Sequence[float], representatives: Sequence[dict[str, Any]], top_k: int = 2) -> list[dict[str, Any]]:
    """Route a query to the nearest representative vectors by cosine similarity."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not representatives:
        return []
    query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
    matrix = np.asarray([r["embedding"] for r in representatives], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != query.shape[1]:
        raise ValueError("query and representative embedding dimensions must match")
    scores = (_normalise(query) @ _normalise(matrix).T)[0]
    return [{**representatives[int(i)], "score": float(scores[int(i)])} for i in np.argsort(-scores)[:top_k]]


def candidate_child_ids(routed_groups: Iterable[dict[str, Any]]) -> list[str]:
    """Expand selected groups to unique original chunk IDs for fine search."""
    seen: set[str] = set()
    output = []
    for group in routed_groups:
        for child_id in group["child_ids"]:
            child_id = str(child_id)
            if child_id not in seen:
                seen.add(child_id)
                output.append(child_id)
    return output
