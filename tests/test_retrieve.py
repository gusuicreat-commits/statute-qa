import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from fakes import FakeEmbedder, FakeScorer

from statute_qa.data import Article, corpus_hash
from statute_qa.retrieve.base import Hit
from statute_qa.retrieve.bm25 import BM25Retriever
from statute_qa.retrieve.dense import DenseRetriever
from statute_qa.retrieve.hybrid import HybridRetriever
from statute_qa.retrieve.rerank import RerankRetriever


def test_bm25(articles: list[Article], tmp_path: Path) -> None:
    queries = ["拖欠工资！", "退租押金。"]
    cold = BM25Retriever(articles, tmp_path).search_batch(queries, 2)
    assert [hits[0].article_id for hits in cold] == [17, 39]
    assert BM25Retriever(articles, tmp_path).search_batch(queries, 2) == cold


def test_dense_ranking_and_caches(articles: list[Article], tmp_path: Path) -> None:
    first = FakeEmbedder()
    retriever = DenseRetriever(articles, first, tmp_path)
    queries = ["退押金", "工资", "退押金"]
    hits = retriever.search_batch(queries, 1)
    assert [row[0].article_id for row in hits] == [39, 17, 39]
    assert hits[0][0].score == pytest.approx(1.0)
    assert first.document_calls == [[f"{a.name} {a.content}" for a in articles]]
    assert first.query_calls == [["退押金", "工资"]]

    second = FakeEmbedder()
    cached = DenseRetriever(articles, second, tmp_path)
    assert cached.search_batch(queries, 1) == hits
    assert not second.document_calls and not second.query_calls
    cached.search_batch(["退押金", "借款"], 2)
    assert second.query_calls == [["借款"]]

    changed_model = FakeEmbedder("other-model")
    DenseRetriever(articles, changed_model, tmp_path).search_batch(["工资"], 1)
    assert len(changed_model.document_calls) == 1 and changed_model.query_calls == [["工资"]]
    altered = [replace(articles[0], content="变更条文内容"), *articles[1:]]
    DenseRetriever(altered, second, tmp_path).search_batch(["工资"], 1)
    assert len(second.document_calls) == 1 and second.query_calls == [["借款"]]


class FixedRanking:
    name = "fixed"

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.depths: list[int] = []

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        self.depths.append(k)
        return [[Hit(i, 999.0) for i in self.ids[:k]] for _ in queries]


def test_rrf_uses_ranks_and_depth() -> None:
    left, right = FixedRanking([10, 30, 20]), FixedRanking([30, 20, 40])
    fused = HybridRetriever([left, right])
    (hits,) = fused.search_batch(["问题"], 3)
    assert left.depths == right.depths == [50]
    assert [h.article_id for h in hits] == [30, 20, 10]
    assert [h.score for h in hits] == pytest.approx([1 / 62 + 1 / 61, 1 / 63 + 1 / 62, 1 / 61])


def test_rrf_weights() -> None:
    bm25, dense = FixedRanking([20, 10]), FixedRanking([30, 10])
    (hits,) = HybridRetriever([bm25, dense], weights=[0.3, 1.0]).search_batch(["问题"], 3)
    assert hits == [Hit(10, 0.3 / 62 + 1 / 62), Hit(30, 1 / 61), Hit(20, 0.3 / 61)]
    default = HybridRetriever([bm25, dense]).search_batch(["问题"], 3)
    assert default == [[Hit(10, 1 / 62 + 1 / 62), Hit(20, 1 / 61), Hit(30, 1 / 61)]]
    assert HybridRetriever([bm25, dense], weights=[1, 1]).search_batch(["问题"], 3) == default


@pytest.mark.parametrize("weights", [[], [1], [1, 2, 3], [0, 1], [1, -1], [float("nan"), 1], [1, float("inf")]])
def test_rrf_rejects_bad_weights(weights: list[float]) -> None:
    with pytest.raises(ValueError, match="权重"):
        HybridRetriever([FixedRanking([]), FixedRanking([])], weights=weights)


def test_rerank_candidates_and_partial_cache(articles: list[Article], tmp_path: Path) -> None:
    left, right = FixedRanking([73, 17, 39]), FixedRanking([17, 24, 55])
    scorer = FakeScorer()
    texts = {a.id: f"{a.name} {a.content}" for a in articles}
    query = "遗产"
    rerank = RerankRetriever([left, right], scorer, articles, tmp_path, depth=2)
    assert rerank.search_batch([query], 2) == [[Hit(24, 1), Hit(73, 1)]]
    assert left.depths == right.depths == [2]
    assert scorer.calls == [(query, [texts[73], texts[17], texts[24]])]
    assert rerank.candidate_counts == [3]

    cached = FakeScorer()
    rerank = RerankRetriever([left, right], cached, articles, tmp_path, depth=2)
    assert rerank.search_batch([query], 5) == [[Hit(24, 1), Hit(73, 1), Hit(17, 0)]]
    assert not cached.calls
    left.ids = [39, 17]
    assert rerank.search_batch([query], 5) == [[Hit(24, 1), Hit(17, 0), Hit(39, 0)]]
    assert cached.calls == [(query, [texts[39]])]
    model_dir = "rerank-" + sha256(cached.model_id.encode()).hexdigest()
    filename = sha256((cached.instruction + "\n" + query).encode()).hexdigest() + ".json"
    path = tmp_path / model_dir / corpus_hash(articles) / filename
    assert json.loads(path.read_text()) == {"73": 1.0, "17": 0.0, "24": 1.0, "39": 0.0}


@pytest.mark.parametrize("change", ["model", "instruction", "corpus", "query"])
def test_rerank_cache_invalidation(change: str, articles: list[Article], tmp_path: Path) -> None:
    stage = FixedRanking([17])
    RerankRetriever([stage], FakeScorer(), articles, tmp_path).search_batch(["工资"], 1)
    scorer = FakeScorer()
    query = "工资"
    if change == "model":
        scorer.model_id += "@other"
    elif change == "instruction":
        scorer.instruction = "其他说明"
    elif change == "corpus":
        articles = [replace(articles[0], content="变更内容"), *articles[1:]]
    else:
        query = "借款"
    RerankRetriever([stage], scorer, articles, tmp_path).search_batch([query], 1)
    assert scorer.calls == [(query, [f"{articles[0].name} {articles[0].content}"])]


def test_rerank_keeps_scores_published_during_inference(articles: list[Article], tmp_path: Path) -> None:
    other = RerankRetriever([FixedRanking([39])], FakeScorer(), articles, tmp_path)

    class InterleavedScorer(FakeScorer):
        def score(self, query: str, documents: list[str]) -> list[float]:
            other.search_batch([query], 1)
            return super().score(query, documents)

    RerankRetriever([FixedRanking([17])], InterleavedScorer(), articles, tmp_path).search_batch(["工资"], 1)
    cached = FakeScorer()
    both = RerankRetriever([FixedRanking([17, 39])], cached, articles, tmp_path)
    assert both.search_batch(["工资"], 2) == [[Hit(17, 1), Hit(39, 0)]]
    assert not cached.calls


def test_bm25_drops_zero_score_hits(articles: list[Article], tmp_path: Path) -> None:
    assert BM25Retriever(articles, tmp_path).search_batch(["！！！"], k=5) == [[]]


def test_query_cache_follows_prompt(articles: list[Article], tmp_path: Path) -> None:
    DenseRetriever(articles, FakeEmbedder(), tmp_path).search_batch(["押金"], k=1)
    changed = FakeEmbedder(query_prompt="新的提示词: ")
    DenseRetriever(articles, changed, tmp_path).search_batch(["押金"], k=1)
    assert changed.query_calls == [["押金"]]


def test_document_vectors_resume_from_saved_chunks(
    articles: list[Article], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from statute_qa.retrieve import dense

    monkeypatch.setattr(dense, "CHUNK_SIZE", 2)

    class Interrupted(FakeEmbedder):
        def embed_documents(self, texts: list[str]):  # type: ignore[no-untyped-def]
            if self.document_calls:
                raise KeyboardInterrupt
            return super().embed_documents(texts)

    with pytest.raises(KeyboardInterrupt):
        DenseRetriever(articles, Interrupted(), tmp_path)
    resumed = FakeEmbedder()
    retriever = DenseRetriever(articles, resumed, tmp_path)
    assert [len(call) for call in resumed.document_calls] == [len(t) for t in [articles[2:4], articles[4:]] if t]
    assert retriever.documents.shape[0] == len(articles)
    assert not list(tmp_path.glob("dense-*/*.parts"))
