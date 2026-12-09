import os
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..data import Article, corpus_hash
from .base import Hit


class Embedder(Protocol):
    model_id: str
    query_prompt: str
    precision: str

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]: ...

    def embed_queries(self, texts: list[str]) -> NDArray[np.float32]: ...


# 模型名和固定的版本号：版本写进缓存键和结果文件，换版本不会误用旧向量。
MODELS = {
    "0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "4b": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b"),
}
# 问题前的任务说明。generic 是 Qwen 官方示例里的通用说明，用来和别人的结果对照。
INSTRUCTIONS = {
    "legal": "Instruct: 给定一个普通人的法律咨询问题，检索能回答该问题的法条\nQuery: ",
    "generic": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    "none": "",
}


class LocalQwenEmbedder:
    def __init__(self, model: str = "0.6b", instruction: str = "legal", gpu_memory_gb: float | None = None) -> None:
        # transformers 默认会从网上下载加速算子并执行；关掉，保证不同机器跑的是同一份代码。
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "本地向量检索需要 sentence-transformers 和 torch，请运行 uv sync --extra local"
            ) from error
        name, revision = MODELS[model]
        self.model_id = f"{name}@{revision}"
        self.query_prompt = INSTRUCTIONS[instruction]
        # 不指定设备时由 sentence-transformers 自动选择（NVIDIA 显卡、Apple 芯片或 CPU）；精度按模型自带配置。
        # 显存装不下整个模型时，限制显卡上放多少，其余层放在内存里，计算精度不变，只是慢一些。
        kwargs = {}
        if gpu_memory_gb is not None:
            import psutil

            # 明确给出内存预算，放不下显卡的层进内存而不是落到磁盘。
            cpu_gb = psutil.virtual_memory().available / 2**30
            kwargs = {"device_map": "auto", "max_memory": {0: f"{gpu_memory_gb}GiB", "cpu": f"{cpu_gb:.0f}GiB"}}
        self.model = SentenceTransformer(name, revision=revision, model_kwargs=kwargs)
        if gpu_memory_gb is not None:
            placed = set(getattr(self.model[0].auto_model, "hf_device_map", {}).values())
            if "disk" in placed:
                raise RuntimeError("显卡和内存都放不下模型，有部分层落到了磁盘；请调大 --gpu-memory 或换更大内存的机器")
        self.precision = str(self.model.dtype).removeprefix("torch.")

    def _encode(self, texts: list[str], prompt: str, progress: bool) -> NDArray[np.float32]:
        vectors = self.model.encode(
            texts,
            prompt=prompt,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=16,
            show_progress_bar=progress,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        normalized: NDArray[np.float32] = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        return normalized

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        return self._encode(texts, prompt="", progress=True)

    def embed_queries(self, texts: list[str]) -> NDArray[np.float32]:
        return self._encode(texts, prompt=self.query_prompt, progress=False)


def _save_vectors(path: Path, vectors: NDArray[np.float32]) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "vectors.npy"
        np.save(staged, vectors, allow_pickle=False)
        staged.replace(path)


CHUNK_SIZE = 2000


class DenseRetriever:
    name = "dense"

    def __init__(self, articles: list[Article], embedder: Embedder, cache_dir: str | Path) -> None:
        self.articles = articles
        self.embedder = embedder
        model_key = sha256(embedder.model_id.encode()).hexdigest()
        self.cache = Path(cache_dir) / f"dense-{model_key}"
        self.cache.mkdir(parents=True, exist_ok=True)
        digest = corpus_hash(articles)
        path = self.cache / f"documents-{digest}.npy"
        if articles and not path.exists():
            texts = [f"{a.name} {a.content}" for a in articles]
            # 分块算、每块落盘：中途被打断时，重跑只补没算完的块。
            parts = self.cache / f"documents-{digest}-chunk{CHUNK_SIZE}.parts"
            parts.mkdir(exist_ok=True)
            chunks = []
            for start in range(0, len(texts), CHUNK_SIZE):
                part = parts / f"{start:06d}.npy"
                if not part.exists():
                    _save_vectors(part, embedder.embed_documents(texts[start : start + CHUNK_SIZE]))
                chunks.append(np.load(part, allow_pickle=False))
            vectors = np.concatenate(chunks)
            if vectors.ndim != 2 or len(vectors) != len(articles):
                raise ValueError("法条向量数与语料不一致")
            _save_vectors(path, vectors)
            shutil.rmtree(parts, ignore_errors=True)
        if articles:
            self.documents: NDArray[np.float32] = np.load(path, mmap_mode="r", allow_pickle=False)

    def _query_vectors(self, queries: list[str]) -> NDArray[np.float32]:
        prompt = self.embedder.query_prompt
        paths = {q: self.cache / f"query-{sha256((prompt + q).encode()).hexdigest()}.npy" for q in queries}
        missing = [q for q, path in paths.items() if not path.exists()]
        if missing:
            vectors = self.embedder.embed_queries(missing)
            for query, vector in zip(missing, vectors, strict=True):
                _save_vectors(paths[query], vector)
        return np.stack([np.load(paths[q], allow_pickle=False) for q in queries])

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        count = min(k, len(self.articles))
        if not queries or count <= 0:
            return [[] for _ in queries]
        vectors = self._query_vectors(queries)
        results: list[list[Hit]] = []
        for start in range(0, len(vectors), 32):
            scores = vectors[start : start + 32] @ self.documents.T
            for row in scores:
                top = np.argpartition(row, -count)[-count:]
                ranked = top[np.argsort(-row[top], kind="stable")]
                results.append([Hit(self.articles[i].id, float(row[i])) for i in ranked])
        return results
