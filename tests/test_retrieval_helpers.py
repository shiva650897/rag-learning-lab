from rag_lab.prompting import build_grounded_prompt
from rag_lab.retrieval.hybrid_search import bm25_rank, reciprocal_rank_fusion
from rag_lab.retrieval.parent_child import ChildChunk, ParentSection, expand_to_parents


def test_bm25_prioritizes_exact_terms():
    # Three documents make the matching terms discriminative under BM25 IDF.
    texts = [
        "annual leave policy and entitlement",
        "insurance coverage for dependants",
        "annual leave balance and carry forward",
    ]
    ranking = bm25_rank("insurance dependants", texts)
    assert ranking[0] == 1


def test_reciprocal_rank_fusion_combines_rankings():
    fused = reciprocal_rank_fusion([[10, 20], [20, 30]])
    assert fused[0][0] == 20


def test_parent_child_expansion_deduplicates_parents():
    children = [ChildChunk("c1", "p1", "clause A"), ChildChunk("c2", "p1", "clause B")]
    parents = {"p1": ParentSection("p1", "Leave", "Full leave section")}
    result = expand_to_parents(children, parents)
    assert len(result) == 1
    assert result[0].title == "Leave"


def test_prompt_includes_question_and_source_citation_label():
    prompt = build_grounded_prompt("How much leave?", [{"source": "leave.txt", "text": "18 days"}])
    assert "How much leave?" in prompt
    assert "[Source 1: leave.txt]" in prompt
    assert "not establish the answer" in prompt
