import gc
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
def auto_config(monkeypatch: pytest.MonkeyPatch) -> Mock:
    config = Mock()
    config.from_pretrained.return_value = SimpleNamespace(dtype="torch.bfloat16")
    monkeypatch.setitem(sys.modules, "transformers", Mock(AutoConfig=config))
    return config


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
    field: str, sentence_transformer: Mock, articles: list[Article], tmp_path: Path, auto_config: Mock
) -> None:
    auto_config.from_pretrained.return_value = SimpleNamespace(**{field: "torch.bfloat16"})
    embedder = dense.LocalQwenEmbedder()
    name, revision = dense.MODELS["0.6b"]
    auto_config.from_pretrained.assert_called_once_with(name, revision=revision)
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


@pytest.mark.usefixtures("auto_config")
def test_first_query_rejects_wrong_precision(sentence_transformer: Mock) -> None:
    sentence_transformer.return_value.dtype = "torch.float32"
    embedder = dense.LocalQwenEmbedder()
    with pytest.raises(RuntimeError, match="float32.*bfloat16"):
        embedder.embed_queries(["工资"])
    sentence_transformer.return_value.encode.assert_not_called()


@pytest.mark.parametrize("device", ["cuda", "mps", "cpu"])
@pytest.mark.usefixtures("auto_config")
def test_embedder_release_and_reload(device: str, sentence_transformer: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = Mock()
    torch.cuda.is_available.return_value = device == "cuda"
    torch.backends.mps.is_available.return_value = device == "mps"
    monkeypatch.setitem(sys.modules, "torch", torch)
    collect = Mock()
    monkeypatch.setattr(gc, "collect", collect)

    embedder = dense.LocalQwenEmbedder()
    embedder.embed_documents(["工资条款"])
    sentence_transformer.assert_called_once()
    embedder.release()
    assert embedder.model is None
    collect.assert_called_once_with()
    assert torch.cuda.empty_cache.call_count == int(device == "cuda")
    assert torch.mps.empty_cache.call_count == int(device == "mps")
    embedder.embed_queries(["工资"])
    assert sentence_transformer.call_count == 2


@pytest.mark.parametrize(("size", "instruction"), [("0.6b", "legal"), ("4b", "generic")])
def test_local_reranker(size: str, instruction: str, auto_config: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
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
    auto_config.from_pretrained.assert_called_once_with(name, revision=revision)
    assert (scorer.model_id, scorer.precision) == (f"{name}@{revision}", "bfloat16")
    assert scorer.score("工资", []) == []
    encoder.assert_not_called()
    scores = scorer.score("工资", ["工资条款", "遗产条款"])
    encoder.assert_called_once_with(
        name, revision=revision, model_kwargs={"device_map": "auto", "max_memory": {0: "5.5GiB", "cpu": "16GiB"}}
    )
    assert os.environ["USE_HUB_KERNELS"] == "NO"
    encoder.return_value.predict.assert_called_once_with(
        [("工资", "工资条款"), ("工资", "遗产条款")],
        prompt=rerank.INSTRUCTIONS[instruction],
        batch_size=16,
        show_progress_bar=False,
    )
    assert scores == [3.0, -2.0] and all(isinstance(s, float) for s in scores)
    scorer.score("借款", ["借款条款", "遗产条款"])
    encoder.assert_called_once()


@pytest.mark.parametrize(
    ("dtype", "device", "error"),
    [
        ("torch.float32", "cpu", "float32.*bfloat16"),
        ("torch.bfloat16", "disk", "落到了磁盘"),
    ],
)
@pytest.mark.usefixtures("auto_config")
def test_first_score_checks_model(dtype: str, device: str, error: str, monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = Mock()
    encoder.return_value.dtype = dtype
    encoder.return_value.transformers_model = SimpleNamespace(hf_device_map={"layer": device})
    monkeypatch.setitem(sys.modules, "sentence_transformers", Mock(CrossEncoder=encoder))
    scorer = rerank.LocalQwenReranker()
    with pytest.raises(RuntimeError, match=error):
        scorer.score("工资", ["工资条款"])
    assert scorer.model is None
    encoder.return_value.predict.assert_not_called()
