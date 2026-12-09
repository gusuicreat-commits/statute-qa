from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Protocol

from ..data import Article, corpus_hash
from ._qwen import LOCAL_IMPORT_ERROR, check_device_map, check_precision, config_precision, model_kwargs
from .base import Hit, Retriever

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

MODELS = {
    "0.6b": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
    "4b": ("Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5"),
}
INSTRUCTIONS = {
    "legal": "给定一个普通人的法律咨询问题，判断这条法条能否用来回答该问题",
    "generic": "Given a web search query, retrieve relevant passages that answer the query",
}


class Scorer(Protocol):
    model_id: str
    instruction: str
    precision: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class LocalQwenReranker:
    def __init__(self, model: str = "0.6b", instruction: str = "legal", gpu_memory_gb: float | None = None) -> None:
        self.name, self.revision = MODELS[model]
        self.model_id = f"{self.name}@{self.revision}"
        self.instruction = INSTRUCTIONS[instruction]
        self.gpu_memory_gb = gpu_memory_gb
        self.precision = config_precision(self.name, self.revision)
        self.model: CrossEncoder | None = None

    def _load_model(self) -> CrossEncoder:
        if self.model is None:
            try:
                kwargs = model_kwargs(self.gpu_memory_gb)
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise ImportError(LOCAL_IMPORT_ERROR) from error
            model = CrossEncoder(self.name, revision=self.revision, model_kwargs=kwargs)
            check_device_map(model.transformers_model)
            check_precision(model.dtype, self.precision)
            self.model = model
        return self.model

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        pairs = [(query, doc) for doc in documents]
        # 模型的聊天模板把 prompt（system 消息）放入 <Instruct>，LogitScore 返回 yes/no 的 logit 差。
        scores = self._load_model().predict(pairs, prompt=self.instruction, batch_size=16, show_progress_bar=False)
        return [float(score) for score in scores]


@contextmanager
def _cache_lock(directory: Path) -> Iterator[None]:
    # 只在读写 JSON 时持锁，推理可并行。关闭文件时系统释放锁。
    with (directory / ".write.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _read_scores(path: Path) -> dict[str, float]:
    scores: dict[str, float] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return scores


class RerankRetriever:
    name = "rerank"

    def __init__(
        self,
        first_stage: list[Retriever],
        scorer: Scorer,
        articles: list[Article],
        cache_dir: str | Path,
        depth: int = 50,
        after_first_stage: Callable[[], None] | None = None,
    ) -> None:
        self.first_stage = first_stage
        self.scorer = scorer
        self.depth = depth
        self.after_first_stage = after_first_stage
        self.texts = {a.id: f"{a.name} {a.content}" for a in articles}
        model_key = sha256(scorer.model_id.encode()).hexdigest()
        self.cache = Path(cache_dir) / f"rerank-{model_key}" / corpus_hash(articles)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.candidate_counts: list[int] = []

    def _rank(self, query: str, candidates: list[int], k: int) -> list[Hit]:
        key = sha256((self.scorer.instruction + "\n" + query).encode()).hexdigest()
        path = self.cache / f"{key}.json"
        with _cache_lock(self.cache):
            scores = _read_scores(path)
        missing = [i for i in candidates if str(i) not in scores]
        if missing:
            new_scores = self.scorer.score(query, [self.texts[i] for i in missing])
            with _cache_lock(self.cache), TemporaryDirectory(dir=self.cache) as tmp:
                scores = _read_scores(path)
                scores.update((str(i), s) for i, s in zip(missing, new_scores, strict=True))
                staged = Path(tmp) / path.name
                staged.write_text(json.dumps(scores, allow_nan=False), encoding="utf-8")
                staged.replace(path)
        ranked = sorted((Hit(i, scores[str(i)]) for i in candidates), key=lambda hit: (-hit.score, hit.article_id))
        return ranked[: max(0, k)]

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        candidates: list[dict[int, None]] = [{} for _ in queries]
        for retriever in self.first_stage:
            for ids, hits in zip(candidates, retriever.search_batch(queries, self.depth), strict=True):
                for hit in hits:
                    ids[hit.article_id] = None
        self.candidate_counts = [len(ids) for ids in candidates]
        if self.after_first_stage is not None:
            self.after_first_stage()
        return [self._rank(q, list(ids), k) for q, ids in zip(queries, candidates, strict=True)]
