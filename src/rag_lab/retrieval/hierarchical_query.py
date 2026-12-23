"""Online coarse-to-fine retrieval over a saved hierarchical JSON index."""
from __future__ import annotations
from typing import Any, Sequence
import numpy as np
from rag_lab.retrieval.hierarchical import route_to_representatives, candidate_child_ids


def _cosine_scores(query: Sequence[float], vectors: Sequence[Sequence[float]]) -> np.ndarray:
    q = np.asarray(query, dtype=np.float32).reshape(1, -1)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != q.shape[1]:
        raise ValueError("query and chunk embedding dimensions must match")
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return (q @ matrix.T)[0]


def retrieve_hierarchical(query_embedding: Sequence[float], index: dict[str, Any], top_groups: int = 3, top_chunks: int = 5, flat_fallback: bool = True) -> list[dict[str, Any]]:
    """Route through representatives, then rank original chunks as evidence.

    Each chunk record must include an embedding field. Representatives contain
    child_ids linking them to those source chunks. Flat fallback is used if routing
    returns no valid candidates, protecting against a broken/stale hierarchy.
    """
    if top_groups < 1 or top_chunks < 1:
        raise ValueError("top_groups and top_chunks must be at least 1")
    chunks = index.get("chunks", [])
    reps = index.get("representatives", [])
    if not chunks:
        return []
    by_id = {str(chunk["id"]): chunk for chunk in chunks}
    routed = route_to_representatives(query_embedding, reps, top_k=top_groups)
    candidate_ids = candidate_child_ids(routed)
    candidates = [by_id[cid] for cid in candidate_ids if cid in by_id]
    if not candidates and flat_fallback:
        candidates = chunks
    if not candidates:
        return []
    scores = _cosine_scores(query_embedding, [chunk["embedding"] for chunk in candidates])
    order = np.argsort(-scores)[:top_chunks]
    group_by_child = {}
    for group in routed:
        for child_id in group["child_ids"]:
            group_by_child.setdefault(str(child_id), group["id"])
    results = []
    for rank, pos in enumerate(order, start=1):
        chunk = candidates[int(pos)]
        results.append({**chunk, "score": float(scores[int(pos)]), "rank": rank,
                        "routed_group": group_by_child.get(str(chunk["id"]), "flat-fallback")})
    return results
