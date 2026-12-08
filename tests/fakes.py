import numpy as np
from numpy.typing import NDArray


class FakeEmbedder:
    def __init__(self, model_id: str = "test-embedder", query_prompt: str = "Query: ") -> None:
        self.model_id = model_id
        self.query_prompt = query_prompt
        self.precision = "float32"
        self.document_calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []

    @staticmethod
    def vectors(texts: list[str]) -> NDArray[np.float32]:
        keywords = ["工资", "遗产", "押金", "借款"]
        rows = [[float(word in text) for word in keywords] + [0.25] for text in texts]
        matrix = np.array(rows, dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        self.document_calls.append(texts)
        return self.vectors(texts)

    def embed_queries(self, texts: list[str]) -> NDArray[np.float32]:
        self.query_calls.append(texts)
        return self.vectors(texts)
