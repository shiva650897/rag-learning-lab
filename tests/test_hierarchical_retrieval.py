import pytest
from rag_lab.retrieval.hierarchical import build_representatives, route_to_representatives, candidate_child_ids


def test_representatives_keep_source_links():
    chunks = [{"id":"c1","text":"Parents are excluded from the base plan."}, {"id":"c2","text":"Employees can add a spouse."}, {"id":"c3","text":"Annual leave is twenty days."}]
    reps = build_representatives(chunks, [[1,0],[0.9,0.1],[0,1]], [0,0,1])
    assert len(reps) == 2
    assert reps[0]["child_ids"] == ["c1", "c2"]
    assert reps[0]["chunk_count"] == 2


def test_query_routes_to_relevant_group_and_expands_children():
    chunks = [{"id":"insurance-1","text":"Parents are not covered by default."}, {"id":"leave-1","text":"Annual leave entitlement is twenty days."}]
    reps = build_representatives(chunks, [[1,0],[0,1]], [10,20])
    routed = route_to_representatives([0.95,0.05], reps, top_k=1)
    assert routed[0]["id"] == "cluster-10"
    assert candidate_child_ids(routed) == ["insurance-1"]


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        build_representatives([{"id":"x","text":"x"}], [], [])
