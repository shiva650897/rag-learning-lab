"""Educational BM25 + dense retrieval fusion example."""
from collections import defaultdict
from rank_bm25 import BM25Okapi

def tokenize(text: str) -> list[str]:
    # Intentionally simple tokenizer; production should use language-aware analysis.
    return [t.strip(".,?!:;()[]{}\"'").lower() for t in text.split() if t.strip()]

def reciprocal_rank_fusion(rankings: list[list[int]], rrf_k: int = 60) -> list[tuple[int, float]]:
    """Fuse ranked lists by document/chunk integer ID using reciprocal rank fusion."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)

def bm25_rank(query: str, texts: list[str]) -> list[int]:
    if not texts:
        return []
    bm25 = BM25Okapi([tokenize(text) for text in texts])
    scores = bm25.get_scores(tokenize(query))
    return sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)
