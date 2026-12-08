import pytest

from statute_qa.metrics import mrr_at_k, recall_at_k


@pytest.mark.parametrize(
    ("ranked", "k", "recall", "mrr"),
    [
        ([11, 23], 2, 1.0, 1.0),
        ([9, 23, 11], 2, 0.5, 0.5),
        ([9, 3, 23, 11], 4, 1.0, 1 / 3),
        ([9, 3, 23, 11], 2, 0.0, 0.0),
        ([3, 9], 10, 0.0, 0.0),
        ([11, 11], 2, 0.5, 1.0),
    ],
)
def test_multi_gold(ranked: list[int], k: int, recall: float, mrr: float) -> None:
    assert recall_at_k(ranked, (11, 23), k) == recall
    assert mrr_at_k(ranked, (11, 23), k) == mrr
