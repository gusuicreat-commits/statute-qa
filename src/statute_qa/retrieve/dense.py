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

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]: ...

    def embed_queries(self, texts: list[str]) -> NDArray[np.float32]: ...


class LocalQwenEmbedder:
    model_name = "Qwen/Qwen3-Embedding-0.6B"
    revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    model_id = f"{model_name}@{revision}"
    query_prompt = "Instruct: 给定一个普通人的法律咨询问题，检索能回答该问题的法条\nQuery: "

    def __init__(self) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "本地向量检索需要 sentence-transformers 和 torch，请运行 uv sync --extra local"
            ) from error
        device = "mps" if torch.backends.mps.is_available() else None
        self.model = SentenceTransformer(self.model_name, revision=self.revision, device=device)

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
            parts = self.cache / f"documents-{digest}.parts"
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
            for part in parts.iterdir():
                part.unlink()
            parts.rmdir()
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
