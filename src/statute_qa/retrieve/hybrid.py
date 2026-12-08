from collections import defaultdict

from .base import Hit, Retriever


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], depth: int = 50) -> None:
        self.retrievers = retrievers
        self.depth = depth

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        scores: list[dict[int, float]] = [defaultdict(float) for _ in queries]
        for retriever in self.retrievers:
            for totals, hits in zip(scores, retriever.search_batch(queries, self.depth), strict=True):
                for rank, hit in enumerate(hits, start=1):
                    totals[hit.article_id] += 1 / (60 + rank)
        return [
            [Hit(i, totals[i]) for i in sorted(totals, key=lambda i: (-totals[i], i))[: max(0, k)]] for totals in scores
        ]
