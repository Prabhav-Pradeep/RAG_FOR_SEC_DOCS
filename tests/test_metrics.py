from pytest import approx

from src.evaluation.metrics import first_gold_rank, hit_at_k, mean_reciprocal_rank


def test_first_gold_rank_is_one_based():
    assert first_gold_rank([7, 3, 9, 1], [9, 1]) == 3


def test_first_gold_rank_top_result():
    assert first_gold_rank([9, 3], [9]) == 1


def test_first_gold_rank_not_found():
    assert first_gold_rank([7, 3], [9, 1]) is None


def test_hit_at_k_counts_none_as_miss():
    assert hit_at_k([1, 3, None, 6], 3) == 0.5


def test_hit_at_k_uses_k():
    # regression test: k was once hardcoded to 3
    assert hit_at_k([4], 5) == 1.0
    assert hit_at_k([4], 3) == 0.0


def test_hit_at_k_empty():
    assert hit_at_k([], 3) == 0.0


def test_mrr_averages_reciprocal_ranks():
    assert mean_reciprocal_rank([1, 2, None, 4]) == approx((1 + 0.5 + 0 + 0.25) / 4)


def test_mrr_empty():
    assert mean_reciprocal_rank([]) == 0.0
