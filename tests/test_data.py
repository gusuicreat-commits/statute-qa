from pathlib import Path

import pytest

from statute_qa.data import Article, Query, load_queries, load_splits


def test_load_fields(raw: Path, articles: list[Article]) -> None:
    assert articles[0] == Article(17, "劳动法工资条款", "工资应当按月支付。\n不得拖欠工资。")
    queries = load_queries(raw / "queries.json")
    assert queries[4] == Query(22, "遗产归谁？\n谁来管理？", (24, 73))


def test_splits(raw: Path) -> None:
    queries = load_queries(raw / "queries.json")
    dev, qrels = raw / "stard_dev.query.txt", raw / "stard_qrels.dev.tsv"
    splits = load_splits(queries, dev, qrels, tune_size=2, seed=42)
    assert splits == load_splits(queries, dev, qrels, tune_size=2, seed=42)
    test, train, tune = (set(splits[key]) for key in ("test", "train", "tune"))
    assert [q.id for q in splits["test"]] == [15, 22]
    assert train | test == set(queries)
    assert train.isdisjoint(test) and tune <= train
    assert len(tune) == 2 and [q.id for q in splits["tune"]] == [2, 19]


@pytest.mark.parametrize(
    ("filename", "old", "new"),
    [
        ("stard_qrels.dev.tsv", "22\t24", "22\t39"),
        ("stard_dev.query.txt", "谁来管理", "谁 来管理"),
    ],
)
def test_split_mismatch_names_question(raw: Path, tmp_path: Path, filename: str, old: str, new: str) -> None:
    paths = {name: raw / name for name in ("stard_dev.query.txt", "stard_qrels.dev.tsv")}
    text = paths[filename].read_text(encoding="utf-8")
    paths[filename] = tmp_path / filename
    paths[filename].write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match="22"):
        load_splits(load_queries(raw / "queries.json"), paths["stard_dev.query.txt"], paths["stard_qrels.dev.tsv"])
