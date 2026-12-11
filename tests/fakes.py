from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from statute_qa.llm import Completion


class FakeChatClient:
    model = "test-chat"
    endpoint = "https://fake.example/v1"

    def __init__(self, replies: dict[str, Completion | Exception]) -> None:
        self.replies = replies
        self.calls: list[str] = []
        self.efforts: list[str | None] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
        reasoning_effort: str | None = None,
    ) -> Completion:
        question = str(messages[-1]["content"]).removeprefix("问题：").partition("\n\n法条：\n")[0]
        self.calls.append(question)
        self.efforts.append(reasoning_effort)
        reply = self.replies[question]
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeAgentClient:
    model = "test-agent"
    endpoint = "https://fake.example/v1"

    def __init__(self, replies: dict[str, list[Completion | Exception]]) -> None:
        self.replies = {question: iter(rounds) for question, rounds in replies.items()}
        self.calls: list[tuple[list[Mapping[str, object]], list[dict[str, object]] | None, str | None]] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
        reasoning_effort: str | None = None,
    ) -> Completion:
        self.calls.append((list(messages), tools, reasoning_effort))
        question = str(messages[1]["content"]).removeprefix("问题：")
        reply = next(self.replies[question])
        if isinstance(reply, Exception):
            raise reply
        return reply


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


class FakeScorer:
    def __init__(self, model_id: str = "test-reranker", instruction: str = "相关法条") -> None:
        self.model_id = model_id
        self.instruction = instruction
        self.precision = "bfloat16"
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, documents))
        keywords = [word for word in ["工资", "遗产", "押金", "借款"] if word in query]
        return [float(sum(word in doc for word in keywords)) for doc in documents]
