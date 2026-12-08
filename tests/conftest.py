from pathlib import Path

import pytest

from statute_qa.data import Article, load_corpus


@pytest.fixture
def raw() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def articles(raw: Path) -> list[Article]:
    return load_corpus(raw / "corpus.jsonl")
