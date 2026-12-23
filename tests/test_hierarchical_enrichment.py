import pytest
from rag_lab.retrieval.hierarchical_enrichment import enrich_text, cluster_vectors, create_hierarchy


def test_enrichment_extracts_keywords_and_preserves_metadata():
    result = enrich_text("Parents are excluded from the employee health insurance plan. Coverage requires enrollment.", {"source": "insurance_policy.txt"})
    assert "insurance" in result["keywords"]
    assert result["metadata"]["source"] == "insurance_policy.txt"
    assert result["summary"].startswith("Parents")


def test_cluster_count_is_bounded_and_deterministic():
    vectors = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]
    first = cluster_vectors(vectors, max_clusters=2, min_cluster_size=2)
    second = cluster_vectors(vectors, max_clusters=2, min_cluster_size=2)
    assert first == second
    assert len(set(first)) <= 2


def test_hierarchy_links_representatives_to_original_chunks_and_keeps_vectors():
    chunks = [{"id":"ins-1", "text":"Parents are excluded from health insurance.", "metadata":{"source":"insurance.txt"}},
              {"id":"leave-1", "text":"Annual leave is twenty days.", "metadata":{"source":"leave.txt"}}]
    hierarchy = create_hierarchy(chunks, [[1,0], [0,1]], max_clusters=2, min_cluster_size=1)
    child_ids = {child for rep in hierarchy["representatives"] for child in rep["child_ids"]}
    assert child_ids == {"ins-1", "leave-1"}
    assert hierarchy["chunk_count"] == 2
    assert all(len(chunk["embedding"]) == 2 for chunk in hierarchy["chunks"])


def test_empty_embeddings_are_rejected():
    with pytest.raises(ValueError):
        cluster_vectors([])
