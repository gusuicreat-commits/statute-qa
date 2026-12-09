import math
from collections import defaultdict
from numbers import Real

from .base import Hit, Retriever


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], depth: int = 50, weights: list[float] | None = None) -> None:
        self.retrievers = retrievers
        self.depth = depth
        self.weights = [1.0] * len(retrievers) if weights is None else list(weights)
        if len(self.weights) != len(retrievers):
            raise ValueError("权重数量必须与检索器数量一致")
        if not all(isinstance(w, Real) and math.isfinite(w) and w > 0 for w in self.weights):
            raise ValueError("权重必须是有限正数")

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        scores: list[dict[int, float]] = [defaultdict(float) for _ in queries]
        for retriever, weight in zip(self.retrievers, self.weights, strict=True):
            for totals, hits in zip(scores, retriever.search_batch(queries, self.depth), strict=True):
                for rank, hit in enumerate(hits, start=1):
                    totals[hit.article_id] += weight / (60 + rank)
        return [
            [Hit(i, totals[i]) for i in sorted(totals, key=lambda i: (-totals[i], i))[: max(0, k)]] for totals in scores
        ]
