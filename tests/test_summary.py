import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from statute_qa.summary import build, main


def _write(root: Path, name: str, report: dict[str, Any]) -> str:
    (root / name).write_text(json.dumps(report), encoding="utf-8")
    return name


def _answer(rule: str, answer_rate: float, tier: bool = False, mode: str = "normal") -> dict[str, Any]:
    config: dict[str, Any] = {"fixed_config": {"answer_rule": rule}} if tier else {"answer_rule": rule}
    config["mode"] = mode
    queries = [
        {"query_id": 7, "answered": True, "answer_article_ids": [1], "gold_ids": [1]},
        {"query_id": 8, "answered": True, "answer_article_ids": [2], "gold_ids": [1]},
        {"query_id": 9, "answered": False, "answer_article_ids": [1], "gold_ids": [1]},
    ]
    return {"config": config, "metrics": {"answer_rate": answer_rate, "num_queries": 3}, "queries": queries}


def test_build_rows_with_sources_and_no_gold(tmp_path: Path) -> None:
    retrieval = _write(tmp_path, "r.json", {"config": {}, "metrics": {"recall@10": 0.7, "extra": 1}})
    normal = _write(tmp_path, "a.json", _answer("rule1", 0.9))
    no_gold = _write(tmp_path, "b.json", _answer("rule1", 0.4, tier=True, mode="no-gold"))
    manifest = {
        "sections": [
            {"id": "r", "kind": "retrieval", "title": "找", "note": "n", "rows": [{"label": "甲", "run": retrieval}]},
            {
                "id": "a",
                "kind": "answer",
                "title": "答",
                "rows": [{"label": "乙", "run": normal, "no_gold_run": no_gold, "used": True}],
            },
        ]
    }
    summary = build(manifest, tmp_path)
    first, second = summary["sections"]
    assert first["note"] == "n" and "rows" in first
    (row,) = first["rows"]
    assert row["metrics"]["recall@10"] == 0.7 and row["metrics"]["recall@50"] is None
    assert "extra" not in row["metrics"] and row["used"] is False
    assert row["sources"] == [
        {"file": "r.json", "sha256": hashlib.sha256((tmp_path / "r.json").read_bytes()).hexdigest()}
    ]
    (row,) = second["rows"]
    assert row["used"] is True and row["gold_answered"] == 1 and row["num_queries"] == 3
    assert row["answer_rule"] == "rule1" and row["no_gold_answer_rate"] == 0.4
    assert [s["file"] for s in row["sources"]] == ["a.json", "b.json"]


def test_build_rejects_mixed_rules(tmp_path: Path) -> None:
    old = _write(tmp_path, "old.json", _answer("rule0", 0.5, mode="no-gold"))
    new = _write(tmp_path, "new.json", _answer("rule1", 0.9))
    pair = {"sections": [{"kind": "answer", "title": "答", "rows": [{"label": "乙", "run": new, "no_gold_run": old}]}]}
    with pytest.raises(SystemExit, match="规则版本不同"):
        build(pair, tmp_path)
    old = _write(tmp_path, "old.json", _answer("rule0", 0.5))
    rows = [{"label": "甲", "run": old}, {"label": "乙", "run": new}]
    with pytest.raises(SystemExit, match="规则版本不一致"):
        build({"sections": [{"kind": "answer", "title": "答", "rows": rows}]}, tmp_path)
    with pytest.raises(SystemExit, match="不认识"):
        build({"sections": [{"kind": "other", "title": "x", "rows": []}]}, tmp_path)


def test_build_rejects_swapped_or_mismatched_pair(tmp_path: Path) -> None:
    normal = _write(tmp_path, "a.json", _answer("rule1", 0.9))
    no_gold = _write(tmp_path, "b.json", _answer("rule1", 0.4, mode="no-gold"))

    def build_pair(run: str, no_gold_run: str) -> None:
        rows = [{"label": "乙", "run": run, "no_gold_run": no_gold_run}]
        build({"sections": [{"kind": "answer", "title": "答", "rows": rows}]}, tmp_path)

    with pytest.raises(SystemExit, match="run 要放正常提问的报告"):
        build_pair(no_gold, normal)
    other = _answer("rule1", 0.4, mode="no-gold")
    other["queries"][0]["query_id"] = 99
    with pytest.raises(SystemExit, match="题目不一样"):
        build_pair(normal, _write(tmp_path, "c.json", other))


def test_build_rejects_reports_without_rule(tmp_path: Path) -> None:
    old = _answer("rule0", 0.5)
    del old["config"]["answer_rule"]
    rows = [{"label": "甲", "run": _write(tmp_path, "a.json", old), "no_gold_run": _write(tmp_path, "b.json", old)}]
    with pytest.raises(SystemExit, match="没有记录回答规则版本"):
        build({"sections": [{"kind": "answer", "title": "答", "rows": rows}]}, tmp_path)


def test_main_keeps_old_summary_when_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _write(tmp_path, "r.json", {"config": {}, "metrics": {"recall@10": 0.7}})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"sections": [{"kind": "retrieval", "title": "找", "rows": [{"label": "甲", "run": run}]}]})
    )
    out = tmp_path / "summary.json"
    args = ["--manifest", str(manifest), "--out", str(out), "--root", str(tmp_path)]
    main(args)
    old = out.read_text(encoding="utf-8")
    assert json.loads(old)["sections"][0]["rows"][0]["label"] == "甲"

    def broken(src: Any, dst: Any) -> None:
        raise OSError("磁盘满")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        main(args)
    monkeypatch.undo()
    assert out.read_text(encoding="utf-8") == old
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json", "r.json", "summary.json"]
