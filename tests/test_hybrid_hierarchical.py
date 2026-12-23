import pytest

from rag_lab.retrieval.hybrid_hierarchical import (
    reciprocal_rank_fusion,
    retrieve_hybrid_hierarchical,
    tokenize,
)


def sample_index():
    chunks = [
        {"id": "insurance-1", "text": "Parents may be added to the voluntary health insurance rider.", "embedding": [1.0, 0.0], "metadata": {"source": "insurance.txt"}},
        {"id": "leave-1", "text": "Annual leave entitlement is twenty working days.", "embedding": [0.0, 1.0], "metadata": {"source": "leave.txt"}},
        {"id": "insurance-2", "text": "Dependent parents require an additional premium for coverage.", "embedding": [0.8, 0.2], "metadata": {"source": "insurance.txt"}},
    ]
    return {
        "chunks": chunks,
        "representatives": [
            {"id": "insurance-group", "embedding": [0.95, 0.05], "child_ids": ["insurance-1", "insurance-2"]},
            {"id": "leave-group", "embedding": [0.0, 1.0], "child_ids": ["leave-1"]},
        ],
    }


def test_tokenizer_normalizes_case_and_punctuation():
    assert tokenize("Health-Insurance, PARENTS!") == ["health", "insurance", "parents"]


def test_rrf_rewards_documents_present_in_both_rankings():
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], rrf_k=60)
    assert scores["a"] == pytest.approx(scores["b"])
    assert scores["a"] > reciprocal_rank_fusion([["c"]], rrf_k=60)["c"]


def test_hybrid_retrieval_returns_source_chunks_and_component_scores():
    hits = retrieve_hybrid_hierarchical(
        "voluntary insurance rider parents", [1.0, 0.0], sample_index(),
        top_groups=1, top_chunks=2,
    )
    assert {hit["id"] for hit in hits} == {"insurance-1", "insurance-2"}
    assert hits[0]["rrf_score"] >= hits[1]["rrf_score"]
    assert all("dense_score" in hit and "bm25_score" in hit for hit in hits)
    assert all(hit["metadata"]["source"] == "insurance.txt" for hit in hits)


def test_optional_reranker_reorders_selected_evidence():
    def fake_reranker(query, documents):
        return [0.1 if "Parents may" in doc else 0.9 for doc in documents]

    hits = retrieve_hybrid_hierarchical(
        "parents coverage", [1.0, 0.0], sample_index(),
        top_groups=1, top_chunks=2, reranker=fake_reranker,
    )
    assert hits[0]["id"] == "insurance-2"
    assert hits[0]["rerank_score"] == pytest.approx(0.9)


def test_reranker_must_return_one_score_per_document():
    with pytest.raises(ValueError, match="one score"):
        retrieve_hybrid_hierarchical(
            "parents", [1.0, 0.0], sample_index(),
            top_groups=1, top_chunks=2, reranker=lambda q, docs: [0.2],
        )


def test_stale_routes_use_flat_fallback():
    index = sample_index()
    index["representatives"][0]["child_ids"] = ["missing"]
    hits = retrieve_hybrid_hierarchical(
        "parents", [1.0, 0.0], index, top_groups=1, top_chunks=1,
    )
    assert hits[0]["routed_group"] == "flat-fallback"


def test_empty_and_invalid_queries():
    assert retrieve_hybrid_hierarchical("anything", [1.0, 0.0], {"chunks": []}) == []
    with pytest.raises(ValueError, match="query"):
        retrieve_hybrid_hierarchical("  ", [1.0, 0.0], sample_index())
