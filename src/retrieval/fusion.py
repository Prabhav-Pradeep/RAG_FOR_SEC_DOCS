"""
Reciprocal Rank Fusion (RRF), kept free of models and indices so it can be unit-tested.

Each ranking is a list of doc ids, best first. A doc at rank r (1-based) in a ranking
earns 1 / (k + r); its fused score is the sum over all rankings it appears in.
Only RANKS are used, never the original scores, so rankings whose scores live on
incompatible scales (cosine similarity vs BM25) can be combined without normalizing.
"""

RRF_K = 60   # standard constant from the original RRF paper; dampens the gap between top ranks


def reciprocal_rank_fusion(rankings: list, k: int = RRF_K, top_n: int = 20) -> list:
    """
    rankings = [[doc ids from dense, best first], [doc ids from BM25, best first], ...]
    -> [(doc_id, score), ...] sorted by score, highest first, at most top_n.
    Ties keep the order in which docs were first seen (Python's sort is stable).
    """
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
