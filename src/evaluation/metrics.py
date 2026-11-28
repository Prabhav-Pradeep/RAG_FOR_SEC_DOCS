"""
Retrieval metrics. Pure functions (lists in, numbers out), so they're easy to unit-test.

A "rank" here is the 1-based position of the FIRST gold chunk in a retriever's results,
or None if no gold chunk was retrieved at all.
"""


def first_gold_rank(retrieved_ids: list, gold_ids: list):
    """
    retrieved_ids: chunk ids in the order the retriever returned them (best first)
    gold_ids:      chunk ids that contain the answer

        ([7, 3, 9, 1], [9, 1]) -> 3      (9 is gold and sits at position 3)
        ([7, 3],       [9, 1]) -> None   (no gold chunk retrieved)
    """
    # TODO (you): walk through retrieved_ids with a 1-based position
    #   (enumerate(retrieved_ids, start=1)); return the position of the first id that is in gold_ids.
    #   If the loop finishes without finding one, return None.
    #   Tip: turn gold_ids into a set first, so each "in" check is O(1).

    for i, id in enumerate(retrieved_ids):
        if id in gold_ids:
            return i+1
    return None


def hit_at_k(ranks: list, k: int) -> float:
    """
    Fraction of questions whose first gold chunk is at rank <= k.  None counts as a miss.

        ([1, 3, None, 6], k=3) -> 0.5     (2 of 4 questions hit in the top 3)
        ([], k=3)              -> 0.0
    """
    # TODO (you)
    length = len(ranks)
    count = 0
    if length ==0:
        return 0
    for r in ranks:
        if r!=None and r<=k :
            count+=1
    return count/len(ranks)


def mean_reciprocal_rank(ranks: list) -> float:
    """
    Average of 1/rank over all questions; a None (not found) contributes 0.

        ([1, 2, None, 4]) -> (1 + 0.5 + 0 + 0.25) / 4 = 0.4375
        ([])              -> 0.0
    """
    # TODO (you)
    if len(ranks)==0:
        return 0
    summer = 0
    for r in ranks:
        if r!=None:
            summer+=1/r
    return summer/len(ranks)