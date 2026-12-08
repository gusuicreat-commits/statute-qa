import logging
import string
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import bm25s
import jieba

from ..data import Article, corpus_hash
from .base import Hit


def _tokens(text: str) -> list[str]:
    return [
        word
        for word in jieba.lcut(text)
        if not word.isspace()
        and not all(char in string.punctuation or unicodedata.category(char).startswith("P") for char in word)
    ]


class BM25Retriever:
    name = "bm25"

    def __init__(self, articles: list[Article], cache_dir: str | Path = Path("data/cache")) -> None:
        jieba.setLogLevel(logging.WARNING)
        self.articles = articles
        cache_dir = Path(cache_dir)
        index_dir = cache_dir / f"bm25-{bm25s.__version__}-jieba-{jieba.__version__}-{corpus_hash(articles)}"
        if index_dir.is_dir():
            self.index = bm25s.BM25.load(index_dir, show_progress=False)
            return
        self.index = bm25s.BM25()
        if not articles:
            return
        self.index.index([_tokens(f"{a.name} {a.content}") for a in articles], show_progress=False)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_dir) as tmp:
            staged = Path(tmp) / "index"
            self.index.save(staged, show_progress=False)
            try:
                staged.rename(index_dir)
            except OSError:
                if not index_dir.is_dir():  # A concurrent build may have published it first.
                    raise

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        count = min(k, len(self.articles))
        if not queries or count <= 0:
            return [[] for _ in queries]
        rows, scores = self.index.retrieve([_tokens(q) for q in queries], k=count, show_progress=False)
        return [
            [Hit(self.articles[i].id, float(score)) for i, score in zip(row, weights, strict=True) if score > 0]
            for row, weights in zip(rows, scores, strict=True)
        ]
