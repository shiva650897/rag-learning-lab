"""Hybrid dense + BM25 retrieval over hierarchy-routed source chunks."""
from __future__ import annotations

import re
from typing import Any, Callable, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from rag_lab.retrieval.hierarchical import candidate_child_ids, route_to_representatives
from rag_lab.retrieval.hierarchical_query import _cosine_scores

Reranker = Callable[[str, list[str]], Sequence[float]]


def tokenize(text: str) -> list[str]:
    """Small, language-agnostic baseline tokenizer for the learning lab."""
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], rrf_k: int = 60
) -> dict[str, float]:
    """Fuse ranked IDs using RRF; rank positions are one-based."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def make_cross_encoder_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> Reranker:
    """Load an optional local CrossEncoder; model download occurs only on explicit use."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device="cpu")

    def score(query: str, documents: list[str]) -> Sequence[float]:
        pairs = [(query, document) for document in documents]
        return model.predict(pairs).tolist()

    return score


def retrieve_hybrid_hierarchical(
    query: str,
    query_embedding: Sequence[float],
    index: dict[str, Any],
    top_groups: int = 3,
    top_chunks: int = 5,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
    flat_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Route to groups, fuse dense and BM25 rankings, then optionally rerank.

    The default path is entirely local and uses no additional model download.
    A reranker is an injected callable so tests and deployments can choose a
    local cross-encoder or another approved implementation.
    """
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_groups < 1 or top_chunks < 1:
        raise ValueError("top_groups and top_chunks must be at least 1")
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    chunks = index.get("chunks", [])
    if not chunks:
        return []
    by_id = {str(chunk["id"]): chunk for chunk in chunks}
    routed = route_to_representatives(query_embedding, index.get("representatives", []), top_k=top_groups)
    candidate_ids = candidate_child_ids(routed)
    candidates = [by_id[cid] for cid in candidate_ids if cid in by_id]
    if not candidates and flat_fallback:
        candidates = chunks
    if not candidates:
        return []

    dense_scores = _cosine_scores(query_embedding, [chunk["embedding"] for chunk in candidates])
    dense_order = np.argsort(-dense_scores)
    dense_ids = [str(candidates[int(i)]["id"]) for i in dense_order]

    tokenized = [tokenize(chunk.get("text", "")) for chunk in candidates]
    query_tokens = tokenize(query)
    if query_tokens and any(tokenized):
        bm25 = BM25Okapi(tokenized)
        bm25_scores = bm25.get_scores(query_tokens)
        bm25_order = np.argsort(-bm25_scores)
        bm25_ids = [str(candidates[int(i)]["id"]) for i in bm25_order]
    else:
        bm25_scores = np.zeros(len(candidates), dtype=np.float32)
        bm25_ids = [str(chunk["id"]) for chunk in candidates]

    fused_scores = reciprocal_rank_fusion([dense_ids, bm25_ids], rrf_k=rrf_k)
    candidate_by_id = {str(chunk["id"]): chunk for chunk in candidates}
    ordered_ids = sorted(fused_scores, key=lambda item_id: (-fused_scores[item_id], item_id))
    selected_ids = ordered_ids[: min(top_chunks, len(ordered_ids))]
    selected = [candidate_by_id[item_id] for item_id in selected_ids]

    rerank_scores: list[float] | None = None
    if reranker is not None and selected:
        rerank_scores = [float(value) for value in reranker(query, [c["text"] for c in selected])]
        if len(rerank_scores) != len(selected):
            raise ValueError("reranker must return one score per document")
        rerank_order = sorted(range(len(selected)), key=lambda i: (-rerank_scores[i], i))
        selected = [selected[i] for i in rerank_order]
        rerank_scores = [rerank_scores[i] for i in rerank_order]

    group_by_child: dict[str, str] = {}
    for group in routed:
        for child_id in group["child_ids"]:
            group_by_child.setdefault(str(child_id), group["id"])

    results = []
    for rank, chunk in enumerate(selected, start=1):
        item_id = str(chunk["id"])
        candidate_pos = next(i for i, c in enumerate(candidates) if str(c["id"]) == item_id)
        result = {
            **chunk,
            "rank": rank,
            "dense_score": float(dense_scores[candidate_pos]),
            "bm25_score": float(bm25_scores[candidate_pos]),
            "rrf_score": float(fused_scores[item_id]),
            "routed_group": group_by_child.get(item_id, "flat-fallback"),
        }
        if rerank_scores is not None:
            result["rerank_score"] = rerank_scores[rank - 1]
        results.append(result)
    return results
