import json
from pathlib import Path
from typing import Any

import pytest

from statute_qa import tier_eval


def row(
    query_id: int, answered: bool, gold_hit: bool, cost: float | None, seconds: float, **extra: Any
) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "question": f"题{query_id}",
        "mode": "normal",
        "gold_ids": [1],
        "answered": answered,
        "conditional": False,
        "reason": None if answered else "model_refused",
        "answer": "答[1]" if answered else "",
        "valid_article_ids": [1 if gold_hit else 2] if answered else [],
        "answer_article_ids": [1 if gold_hit else 2] if answered else [],
        "invalid_citations": 0,
        "bad_refs": [],
        "missing_facts": [],
        "missing_law": [],
        "citations": [],
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "seconds": seconds,
        "cached": True,
        "cost": cost,
        **extra,
    }


def write(path: Path, mode: str, rows: list[dict[str, Any]], **config: Any) -> Path:
    base = {"mode": mode, "source_run": "r.json", "source_config": {"corpus_sha256": "abc"}, "answer_rule": "r1"}
    path.write_text(json.dumps({"config": base | config, "queries": rows}))
    return path


def test_tier_uses_agent_only_when_fixed_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    fixed = write(
        tmp_path / "fixed.json",
        "normal",
        [row(1, True, True, 0.001, 2, candidate_ids=[1]), row(2, False, False, 0.001, 3, candidate_ids=[2])],
        min_score=None,
        top=5,
    )
    agent = write(
        tmp_path / "agent.json",
        "normal",
        [row(1, True, False, 0.03, 30, read_ids=[2]), row(2, True, True, 0.05, 40, read_ids=[1])],
        max_turns=30,
    )
    tier_eval.main(["--fixed", str(fixed), "--agent", str(agent)])
    (path,) = (tmp_path / "runs").glob("*Z-tier-normal-r.json")
    assert path.name in capsys.readouterr().out
    data = json.loads(path.read_text())
    rows = data["queries"]
    # 第 1 题固定流程答了，对照组的回答和花费都不算；第 2 题拒答，交给对照组，花费和耗时两段相加。
    assert [r["source"] for r in rows] == ["fixed", "agent"]
    assert [r["fixed_reason"] for r in rows] == [None, "model_refused"]
    assert rows[1]["answer_article_ids"] == [1] and rows[1]["seconds"] == 43
    assert (rows[0]["prompt_tokens"], rows[1]["prompt_tokens"]) == (10, 20)
    assert [r["cost"] for r in rows] == pytest.approx([0.001, 0.051])
    metrics = data["metrics"]
    assert metrics["answer_rate"] == 1 and metrics["answered_gold_hit_rate"] == 1
    assert metrics["handoff_rate"] == 0.5 and metrics["unknown_cost_queries"] == 0
    assert metrics["mean_cost"] == pytest.approx(0.026) and metrics["p95_cost"] == pytest.approx(0.051)
    assert metrics["mean_seconds"] == 22.5 and metrics["p95_seconds"] == 43


def test_tier_cost_unknown_when_either_side_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    old = row(1, False, False, None, 1)
    del old["cost"]  # 早于价格参数的固定流程结果没有这个字段
    fixed = write(tmp_path / "f.json", "normal", [old], min_score=None, top=5)
    agent = write(tmp_path / "a.json", "normal", [row(1, True, True, 0.02, 9)], max_turns=30)
    tier_eval.main(["--fixed", str(fixed), "--agent", str(agent)])
    (path,) = (tmp_path / "runs").glob("*.json")
    data = json.loads(path.read_text())
    assert data["queries"][0]["cost"] is None and data["metrics"]["unknown_cost_queries"] == 1


@pytest.mark.parametrize(
    ("fixed_mode", "agent_mode", "agent_source", "source_config", "min_score", "agent_ids", "question", "message"),
    [
        ("normal", "no-gold", "r.json", {"corpus_sha256": "abc"}, None, [1], "题1", "模式"),
        ("unrelated", "unrelated", "r.json", {"corpus_sha256": "abc"}, None, [1], "题1", "模式"),
        ("normal", "normal", "other.json", {"corpus_sha256": "abc"}, None, [1], "题1", "source_run"),
        # 同名但内容不同的检索文件
        ("normal", "normal", "r.json", {"corpus_sha256": "zzz"}, None, [1], "题1", "source_config"),
        ("normal", "normal", "r.json", {"corpus_sha256": "abc"}, 0.5, [1], "题1", "min-score"),
        ("normal", "normal", "r.json", {"corpus_sha256": "abc"}, None, [2], "题1", "题目不一致"),
        ("normal", "normal", "r.json", {"corpus_sha256": "abc"}, None, [1], "别的题", "题干或标准答案"),
    ],
)
def test_tier_rejects_mismatched_runs(
    tmp_path: Path,
    fixed_mode: str,
    agent_mode: str,
    agent_source: str,
    source_config: dict[str, str],
    min_score: float | None,
    agent_ids: list[int],
    question: str,
    message: str,
) -> None:
    fixed = write(tmp_path / "f.json", fixed_mode, [row(1, True, True, 0.001, 1)], min_score=min_score, top=5)
    agent = tmp_path / "a.json"
    agent.write_text(
        json.dumps(
            {
                "config": {
                    "mode": agent_mode,
                    "source_run": agent_source,
                    "source_config": source_config,
                    "max_turns": 30,
                    "answer_rule": "r1",
                },
                "queries": [row(i, True, True, 0.02, 9, question=question) for i in agent_ids],
            }
        )
    )
    with pytest.raises(SystemExit, match=message):
        tier_eval.main(["--fixed", str(fixed), "--agent", str(agent)])


def test_tier_rejects_swapped_reports(tmp_path: Path) -> None:
    fixed = write(tmp_path / "f.json", "normal", [row(1, False, False, 0.001, 1)], min_score=None, top=5)
    with pytest.raises(SystemExit, match="answer_eval"):
        tier_eval.main(["--fixed", str(fixed), "--agent", str(fixed)])


def test_tier_marks_upper_bound_cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    fixed = write(
        tmp_path / "f.json", "normal", [row(1, False, False, 0.001, 1, cost_upper_bound=True)], min_score=None, top=5
    )
    agent = write(tmp_path / "a.json", "normal", [row(1, True, True, 0.02, 9, cost_upper_bound=False)], max_turns=30)
    tier_eval.main(["--fixed", str(fixed), "--agent", str(agent)])
    (path,) = (tmp_path / "runs").glob("*.json")
    data = json.loads(path.read_text())
    assert data["queries"][0]["cost_upper_bound"] is True and data["metrics"]["cost_upper_bound_queries"] == 1


def test_old_agent_report_without_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """旧版对照组报告没有 cost_upper_bound：缓存输入量已知按精确值，未知则花费记为未知。"""
    monkeypatch.chdir(tmp_path)
    fixed = write(
        tmp_path / "f.json",
        "normal",
        [row(i, False, False, 0.001, 1, cost_upper_bound=False) for i in (1, 2)],
        min_score=None,
        top=5,
    )
    agent = write(
        tmp_path / "a.json",
        "normal",
        [row(1, True, True, 0.02, 9, cached_prompt_tokens=4), row(2, True, True, 0.02, 9, cached_prompt_tokens=None)],
        max_turns=30,
    )
    tier_eval.main(["--fixed", str(fixed), "--agent", str(agent)])
    (path,) = (tmp_path / "runs").glob("*.json")
    data = json.loads(path.read_text())
    assert [q["cost"] for q in data["queries"]] == [pytest.approx(0.021), None]
    assert data["metrics"]["mean_prompt_tokens"] == 20 and data["metrics"]["unknown_token_queries"] == 0


@pytest.mark.parametrize(("fixed_rule", "agent_rule"), [(None, "r1"), ("r1", None), ("r1", "r2")])
def test_tier_rejects_reports_under_different_answer_rules(
    tmp_path: Path, fixed_rule: str | None, agent_rule: str | None
) -> None:
    fixed = write(tmp_path / "f.json", "normal", [row(1, False, False, 0.001, 1)], min_score=None, top=5)
    agent = write(tmp_path / "a.json", "normal", [row(1, True, True, 0.02, 9)], max_turns=30)
    for path, rule in ((fixed, fixed_rule), (agent, agent_rule)):
        data = json.loads(path.read_text())
        if rule is None:
            del data["config"]["answer_rule"]
        else:
            data["config"]["answer_rule"] = rule
        path.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="回答规则版本不同"):
        tier_eval.main(["--fixed", str(fixed), "--agent", str(agent)])
