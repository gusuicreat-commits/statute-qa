import json
from pathlib import Path

import pytest
from fakes import FakeEmbedder, FakeScorer

from statute_qa import evaluate


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("dense", []),
        ("hybrid", []),
        ("hybrid", ["--bm25-weight", "0.3"]),
        ("rerank", []),
        ("rerank", ["--reranker", "4b", "--rerank-instruction", "generic"]),
    ],
)
def test_evaluate(
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    extra: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, str, float | None]] = []
    events: list[tuple[str, list[str]]] = []

    class RecordingEmbedder(FakeEmbedder):
        def release(self) -> None:
            (encoded_queries,) = self.query_calls
            events.append(("release", encoded_queries))

    class RecordingScorer(FakeScorer):
        def score(self, query: str, documents: list[str]) -> list[float]:
            events.append(("score", [query]))
            return super().score(query, documents)

    def fake(model: str, instruction: str, gpu_memory_gb: float | None) -> FakeEmbedder:
        calls.append((model, instruction, gpu_memory_gb))
        return RecordingEmbedder()

    scorer_calls: list[tuple[str, str, float | None]] = []

    def fake_scorer(model: str, instruction: str, gpu_memory_gb: float | None) -> FakeScorer:
        scorer_calls.append((model, instruction, gpu_memory_gb))
        return RecordingScorer()

    monkeypatch.setattr(evaluate, "LocalQwenEmbedder", fake)
    monkeypatch.setattr(evaluate, "LocalQwenReranker", fake_scorer)
    monkeypatch.setattr(evaluate, "OFFICIAL_TEST_SIZE", 2)
    monkeypatch.setattr(evaluate, "OFFICIAL_CORPUS_SIZE", 5)
    evaluate.main(
        [
            "--retriever",
            name,
            "--split",
            "test",
            "--limit",
            "5",
            "--data-dir",
            str(raw),
            "--model",
            "4b",
            "--gpu-memory",
            "5.5",
            *extra,
        ]
    )
    assert calls == [("4b", "legal", 5.5)]
    rerank = name == "rerank"
    instruction = "generic" if "--rerank-instruction" in extra else "legal"
    size = "4b" if "--reranker" in extra else "0.6b"
    assert scorer_calls == ([(size, instruction, 5.5)] if rerank else [])
    (path,) = (tmp_path / "runs").glob(f"*Z-{name}-test.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["config"] == {
        "retriever": name,
        "model": "test-embedder",
        "instruction": "legal",
        "precision": "float32",
        "bm25_weight": (0.3 if extra else 1.0) if name == "hybrid" else None,
        "reranker": "test-reranker" if rerank else None,
        "rerank_instruction": instruction if rerank else None,
        "rerank_precision": "bfloat16" if rerank else None,
        "rerank_depth": 50 if rerank else None,
        "mean_candidates": 5.0 if rerank else None,
        "max_candidates": 5 if rerank else None,
        "split": "test",
        "num_queries": 2,
        "seed": 20261208,
        "corpus_size": 5,
        "corpus_sha256": result["config"]["corpus_sha256"],
    }
    assert result["elapsed_seconds"] >= 0
    records = result["queries"]
    questions = [row["question"] for row in records]
    expected_events = [("release", questions)] + [("score", [q]) for q in questions]
    assert events == (expected_events if rerank else [])
    assert [row["query_id"] for row in records] == [15, 22]
    assert records[1]["question"] == "遗产归谁？\n谁来管理？"
    assert records[1]["gold_ids"] == [24, 73]
    for row in records:
        assert len(row["hits"]) == 5
        assert row["hits"][0]["article_id"] in row["gold_ids"]
        assert isinstance(row["hits"][0]["score"], float)
        assert row["recall@10"] == row["mrr@10"] == 1.0
    assert result["metrics"] == {"recall@10": 1.0, "recall@50": 1.0, "mrr@10": 1.0}
    assert "题数=2 Recall@10=100.00% Recall@50=100.00% MRR@10=1.0000" in capsys.readouterr().out


def test_evaluate_rejects_incomplete_test_split(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="应为 308 题，实际 2 题"):
        evaluate.main(["--retriever", "bm25", "--split", "test", "--data-dir", str(raw)])


def test_evaluate_rejects_corpus_missing_gold_articles(
    raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "raw"
    data.mkdir()
    for f in raw.iterdir():
        content = f.read_text(encoding="utf-8")
        if f.name == "corpus.jsonl":
            content = content.replace('{"id":24,', '{"id":999,', 1)
        (data / f.name).write_text(content, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "OFFICIAL_TEST_SIZE", 2)
    monkeypatch.setattr(evaluate, "OFFICIAL_CORPUS_SIZE", 5)
    with pytest.raises(SystemExit, match="缺少 1 条标准答案法条（例如 24）"):
        evaluate.main(["--retriever", "bm25", "--split", "test", "--data-dir", str(data)])


@pytest.mark.parametrize(("option", "value"), [("--model", "0.6b"), ("--instruction", "legal"), ("--gpu-memory", "0")])
def test_bm25_rejects_vector_options(raw: Path, capsys: pytest.CaptureFixture[str], option: str, value: str) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", "bm25", "--split", "test", "--data-dir", str(raw), option, value])
    error = capsys.readouterr().err
    assert option in error and "只对 dense、hybrid、rerank 生效" in error


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_rejects_bad_gpu_memory(raw: Path, capsys: pytest.CaptureFixture[str], value: str) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", "dense", "--split", "test", "--data-dir", str(raw), "--gpu-memory", value])
    assert "--gpu-memory 必须是大于 0 的数" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_rejects_bad_bm25_weight(capsys: pytest.CaptureFixture[str], value: str) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", "hybrid", "--split", "tune", "--bm25-weight", value])
    assert "--bm25-weight 必须是大于 0 的数" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["bm25", "dense", "rerank"])
def test_weight_is_only_for_hybrid(capsys: pytest.CaptureFixture[str], name: str) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", name, "--split", "tune", "--bm25-weight", "1"])
    assert "--bm25-weight 只对 hybrid 生效" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["bm25", "dense", "hybrid"])
@pytest.mark.parametrize(("option", "value"), [("--reranker", "0.6b"), ("--rerank-instruction", "legal")])
def test_rerank_options_only_for_rerank(capsys: pytest.CaptureFixture[str], name: str, option: str, value: str) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", name, "--split", "tune", option, value])
    error = capsys.readouterr().err
    assert option in error and "只对 rerank 生效" in error
