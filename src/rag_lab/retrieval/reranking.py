"""Optional cross-encoder reranking example."""
from sentence_transformers import CrossEncoder

def rerank(question: str, passages: list[str], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """Return (score, passage) pairs sorted by cross-encoder relevance.

    The cross-encoder scores query-passage pairs. It is slower than vector retrieval,
    so first retrieve a moderately sized candidate set, then rerank that set.
    """
    if not passages:
        return []
    model = CrossEncoder(model_name)
    pairs = [(question, passage) for passage in passages]
    scores = model.predict(pairs)
    return sorted(zip(scores.tolist(), passages), key=lambda x: x[0], reverse=True)
