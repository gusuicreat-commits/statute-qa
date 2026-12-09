import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fakes import FakeEmbedder

from statute_qa.data import Article
from statute_qa.retrieve import dense, rerank


@pytest.fixture
def sentence_transformer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    factory = Mock()
    factory.return_value.dtype = "torch.bfloat16"
    factory.return_value.transformers_model = SimpleNamespace(hf_device_map={})
    factory.return_value.encode.side_effect = lambda texts, **kwargs: FakeEmbedder.vectors(texts)
    monkeypatch.setitem(sys.modules, "sentence_transformers", Mock(SentenceTransformer=factory))
    return factory


@pytest.mark.parametrize("field", ["dtype", "torch_dtype"])
def test_lazy_embedding_and_warm_cache(
    field: str, sentence_transformer: Mock, articles: list[Article], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Mock()
    config.from_pretrained.return_value = SimpleNamespace(**{field: "torch.bfloat16"})
    monkeypatch.setitem(sys.modules, "transformers", Mock(AutoConfig=config))
    embedder = dense.LocalQwenEmbedder()
    name, revision = dense.MODELS["0.6b"]
    config.from_pretrained.assert_called_once_with(name, revision=revision)
    assert embedder.precision == "bfloat16"
    sentence_transformer.assert_not_called()

    hits = dense.DenseRetriever(articles, embedder, tmp_path).search_batch(["工资"], 1)
    assert hits[0][0].article_id == 17
    sentence_transformer.assert_called_once_with(name, revision=revision, model_kwargs={})
    assert sentence_transformer.return_value.encode.call_count == 2
    sentence_transformer.reset_mock()
    cached = dense.DenseRetriever(articles, dense.LocalQwenEmbedder(), tmp_path)
    assert cached.search_batch(["工资"], 1) == hits
    sentence_transformer.assert_not_called()


def test_first_query_rejects_wrong_precision(sentence_transformer: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    config = Mock()
    config.from_pretrained.return_value = SimpleNamespace(dtype="bfloat16")
    monkeypatch.setitem(sys.modules, "transformers", Mock(AutoConfig=config))
    sentence_transformer.return_value.dtype = "torch.float32"
    embedder = dense.LocalQwenEmbedder()
    with pytest.raises(RuntimeError, match="float32.*bfloat16"):
        embedder.embed_queries(["工资"])
    sentence_transformer.return_value.encode.assert_not_called()


@pytest.mark.parametrize(("size", "instruction"), [("0.6b", "legal"), ("4b", "generic")])
def test_local_reranker(size: str, instruction: str, monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = Mock()
    encoder.return_value.dtype = "torch.bfloat16"
    encoder.return_value.transformers_model = SimpleNamespace(hf_device_map={"layer": "cpu"})
    encoder.return_value.predict.return_value = [3, -2]
    monkeypatch.setitem(sys.modules, "sentence_transformers", Mock(CrossEncoder=encoder))
    memory = Mock()
    memory.virtual_memory.return_value.available = 16 * 2**30
    monkeypatch.setitem(sys.modules, "psutil", memory)
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    name, revision = rerank.MODELS[size]
    scorer = rerank.LocalQwenReranker(size, instruction, 5.5)
    encoder.assert_called_once_with(
        name, revision=revision, model_kwargs={"device_map": "auto", "max_memory": {0: "5.5GiB", "cpu": "16GiB"}}
    )
    assert os.environ["USE_HUB_KERNELS"] == "NO"
    assert (scorer.model_id, scorer.precision) == (f"{name}@{revision}", "bfloat16")
    scores = scorer.score("工资", ["工资条款", "遗产条款"])
    encoder.return_value.predict.assert_called_once_with(
        [("工资", "工资条款"), ("工资", "遗产条款")],
        prompt=rerank.INSTRUCTIONS[instruction], batch_size=16, show_progress_bar=False,
    )
    assert scores == [3.0, -2.0] and all(isinstance(s, float) for s in scores)
    encoder.return_value.transformers_model.hf_device_map = {"layer": "disk"}
    with pytest.raises(RuntimeError, match="落到了磁盘"):
        rerank.LocalQwenReranker(size, instruction, 5.5)
