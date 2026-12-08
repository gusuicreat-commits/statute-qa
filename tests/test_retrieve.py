from dataclasses import replace
from pathlib import Path

import pytest
from fakes import FakeEmbedder

from statute_qa.data import Article
from statute_qa.retrieve.base import Hit
from statute_qa.retrieve.bm25 import BM25Retriever
from statute_qa.retrieve.dense import DenseRetriever
from statute_qa.retrieve.hybrid import HybridRetriever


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
