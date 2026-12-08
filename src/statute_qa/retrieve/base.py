from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Hit:
    article_id: int
    score: float


class Retriever(Protocol):
    name: str

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]: ...
