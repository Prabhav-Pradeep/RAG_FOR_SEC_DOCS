from pytest import approx

from src.retrieval.fusion import reciprocal_rank_fusion

# Each ranking is a list of doc ids, best first. Score of a doc = sum of 1 / (k + rank).


def test_rrf_score_is_sum_of_reciprocal_ranks():
    # dense: A is #1, B is #2.   bm25: B is #1.
    # A = 1/(60+1)            = 0.016393...
    # B = 1/(60+2) + 1/(60+1) = 0.032522...
    fused = reciprocal_rank_fusion([["A", "B"], ["B"]], k=60)
    assert [doc for doc, _ in fused] == ["B", "A"]
    assert dict(fused)["B"] == approx(1 / 62 + 1 / 61)   # approx: float arithmetic isn't exact


def test_rrf_agreement_beats_a_single_first_place():
    # A = 1/61 (#1 in dense only)   D = 1/61 (#1 in bm25 only)   B = 1/62 + 1/62 (#2 in BOTH)
    # C, E = 1/63 each.  Ties keep first-seen order: A before D, C before E.
    fused = reciprocal_rank_fusion([["A", "B", "C"], ["D", "B", "E"]], k=60)
    assert [doc for doc, _ in fused] == ["B", "A", "D", "C", "E"]
    assert dict(fused)["B"] == approx(1 / 62 + 1 / 62)


def test_rrf_large_k_rewards_agreement_over_a_single_top_rank():
    # k = 0: rank 1 scores 1.0, rank 2 only 0.5, so being #1 in ONE list (A, C = 1.0)
    #        ties with being #2 in BOTH (B = 0.5 + 0.5). All three tie -> first-seen order.
    fused_at_0 = reciprocal_rank_fusion([["A", "B"], ["C", "B"]], k=0)
    assert [doc for doc, _ in fused_at_0] == ["A", "B", "C"]
    # k = 60: rank 1 (1/61) and rank 2 (1/62) are almost equal, so what counts is how many
    #         retrievers ranked a doc highly -> B (2/62) beats A and C (1/61).
    fused_at_60 = reciprocal_rank_fusion([["A", "B"], ["C", "B"]], k=60)
    assert [doc for doc, _ in fused_at_60] == ["B", "A", "C"]


def test_rrf_top_n_cuts_the_list():
    fused = reciprocal_rank_fusion([["A", "B", "C"], ["D", "E"]], top_n=3)
    assert len(fused) == 3


def test_rrf_doc_in_only_one_list_still_appears():
    fused = reciprocal_rank_fusion([["A", "B"], ["B", "C"]])
    assert {doc for doc, _ in fused} == {"A", "B", "C"}


def test_rrf_no_rankings_or_empty_rankings_give_nothing():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
