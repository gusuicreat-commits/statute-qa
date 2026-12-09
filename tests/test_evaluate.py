import json
from pathlib import Path

import pytest
from fakes import FakeEmbedder

from statute_qa import evaluate


@pytest.mark.parametrize("name", ["dense", "hybrid"])
def test_evaluate(
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, str, float | None]] = []

    def fake(model: str, instruction: str, gpu_memory_gb: float | None) -> FakeEmbedder:
        calls.append((model, instruction, gpu_memory_gb))
        return FakeEmbedder()

    monkeypatch.setattr(evaluate, "LocalQwenEmbedder", fake)
    monkeypatch.setattr(evaluate, "OFFICIAL_TEST_SIZE", 2)
    monkeypatch.setattr(evaluate, "OFFICIAL_CORPUS_SIZE", 5)
    evaluate.main(
        ["--retriever", name, "--split", "test", "--limit", "5", "--data-dir", str(raw), "--model", "4b", "--gpu-memory", "5.5"]
    )
    assert calls == [("4b", "legal", 5.5)]
    (path,) = (tmp_path / "runs").glob(f"*Z-{name}-test.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["config"] == {
        "retriever": name,
        "model": "test-embedder",
        "instruction": "legal",
        "precision": "float32",
        "split": "test",
        "num_queries": 2,
        "seed": 20261208,
        "corpus_size": 5,
        "corpus_sha256": result["config"]["corpus_sha256"],
    }
    assert result["elapsed_seconds"] >= 0
    records = result["queries"]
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


def test_evaluate_rejects_corpus_missing_gold_articles(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_bm25_rejects_vector_options(raw: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", "bm25", "--split", "test", "--data-dir", str(raw), "--model", "4b"])
    assert "只对 dense、hybrid 生效" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_rejects_bad_gpu_memory(raw: Path, capsys: pytest.CaptureFixture[str], value: str) -> None:
    with pytest.raises(SystemExit):
        evaluate.main(["--retriever", "dense", "--split", "test", "--data-dir", str(raw), "--gpu-memory", value])
    assert "--gpu-memory 必须是大于 0 的数" in capsys.readouterr().err
