import pytest
from rag_lab.retrieval.hierarchical_query import retrieve_hierarchical


def sample_index():
    return {
        "chunks": [
            {"id":"insurance-1", "text":"Parents are excluded from the base health plan.", "embedding":[1.0,0.0], "metadata":{"source":"insurance_policy.txt"}},
            {"id":"leave-1", "text":"Annual leave entitlement is twenty days.", "embedding":[0.0,1.0], "metadata":{"source":"hr_leave_policy.txt"}},
            {"id":"insurance-2", "text":"Spouse coverage is available after enrollment.", "embedding":[0.9,0.1], "metadata":{"source":"insurance_policy.txt"}},
        ],
        "representatives": [
            {"id":"cluster-insurance", "embedding":[0.95,0.05], "child_ids":["insurance-1","insurance-2"]},
            {"id":"cluster-leave", "embedding":[0.0,1.0], "child_ids":["leave-1"]},
        ],
    }


def test_routes_to_representative_then_returns_original_chunks():
    hits = retrieve_hierarchical([1.0,0.0], sample_index(), top_groups=1, top_chunks=2)
    assert {hit["id"] for hit in hits} == {"insurance-1", "insurance-2"}
    assert all(hit["metadata"]["source"] == "insurance_policy.txt" for hit in hits)
    assert hits[0]["score"] >= hits[1]["score"]


def test_flat_fallback_handles_stale_representative_links():
    index = sample_index()
    index["representatives"][0]["child_ids"] = ["deleted-chunk"]
    hits = retrieve_hierarchical([1.0,0.0], index, top_groups=1, top_chunks=1, flat_fallback=True)
    assert hits[0]["id"] == "insurance-1"
    assert hits[0]["routed_group"] == "flat-fallback"


def test_empty_index_returns_no_hits():
    assert retrieve_hierarchical([1.0,0.0], {"chunks":[], "representatives":[]}) == []


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        retrieve_hierarchical([1.0,0.0], sample_index(), top_chunks=0)
