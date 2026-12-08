from collections.abc import Collection, Sequence


def recall_at_k(ranked_ids: Sequence[int], gold_ids: Collection[int], k: int) -> float:
    gold = set(gold_ids)
    if not gold or k <= 0:
        return 0.0
    return len(gold.intersection(ranked_ids[:k])) / len(gold)


def mrr_at_k(ranked_ids: Sequence[int], gold_ids: Collection[int], k: int) -> float:
    gold = set(gold_ids)
    for rank, article_id in enumerate(ranked_ids[: max(0, k)], start=1):
        if article_id in gold:
            return 1 / rank
    return 0.0
