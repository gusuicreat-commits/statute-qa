from __future__ import annotations

import json
from collections.abc import Callable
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
        # 整组候选按 id 排序后一次打分、整组缓存：批次组成固定，分数不会混用不同批次算出的结果。
        ids = sorted(candidates)
        key_text = "\n".join([self.scorer.instruction, query, ",".join(map(str, ids))])
        path = self.cache / f"{sha256(key_text.encode()).hexdigest()}.json"
        if path.exists():
            scores: list[float] = json.loads(path.read_text(encoding="utf-8"))
        else:
            scores = self.scorer.score(query, [self.texts[i] for i in ids])
            with TemporaryDirectory(dir=self.cache) as tmp:
                staged = Path(tmp) / path.name
                staged.write_text(json.dumps(scores, allow_nan=False), encoding="utf-8")
                staged.replace(path)
        ranked = sorted((Hit(i, s) for i, s in zip(ids, scores, strict=True)), key=lambda h: (-h.score, h.article_id))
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
