import json
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeAgentClient

from statute_qa import agent_eval
from statute_qa.answer import ANSWER_RULE
from statute_qa.data import Article, corpus_hash
from statute_qa.llm import Completion, ToolCall
from statute_qa.pricing import cost, p95


@pytest.fixture
def run_file(tmp_path: Path, articles: list[Article]) -> Path:
    path = tmp_path / "retrieval.json"
    rows = [
        {"query_id": 3, "question": "工资怎么付？", "gold_ids": [17, 55]},
        {"query_id": 1, "question": "遗产归谁？", "gold_ids": [24]},
        {"query_id": 2, "question": "押金怎么办？", "gold_ids": [39]},
    ]
    config = {"corpus_size": len(articles), "corpus_sha256": corpus_hash(articles)}
    path.write_text(json.dumps({"config": config, "queries": rows}), encoding="utf-8")
    return path


@pytest.mark.parametrize("mode", ["normal", "no-gold"])
def test_agent_eval(
    mode: str,
    run_file: Path,
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_EFFORT", "high")
    answer = json.dumps(
        {
            "answer": "按月支付。[1]",
            "missing_facts": [],
            "missing_law": [],
            "citations": [{"ref": 1, "article_id": 17, "quote": "工资应当按月支付。"}],
        }
    )
    refuse = json.dumps({"answer": "还需要遗嘱。", "citations": [], "missing_facts": [], "missing_law": ["遗嘱"]})
    client = FakeAgentClient(
        {
            "工资怎么付？": [
                Completion("", 100, 40, 2, True, (ToolCall("w", "read", '{"ids":[17,17,39]}'),), 50, 20),
                Completion(answer, 200, 80, 4, True, cached_prompt_tokens=100, reasoning_tokens=50),
            ],
            "遗产归谁？": [
                Completion("", 20, 10, 0.5, True, (ToolCall("a", "read", '{"ids":[24]}'),)),
                Completion(refuse, 30, 15, 0.5, False, cached_prompt_tokens=10),
            ],
            "押金怎么办？": [
                Completion("", 40, 5, 1, False, (ToolCall("s", "search", '{"query":"押金"}'),)),
                Completion("", 60, 10, 2, False, (ToolCall("t", "search", '{"query":"退租"}'),)),
            ],
        }
    )
    monkeypatch.setattr(agent_eval, "_client_from_env", lambda: client)
    agent_eval.main(
        [
            "--run",
            str(run_file),
            "--mode",
            mode,
            "--data-dir",
            str(raw),
            "--max-turns",
            "2",
            "--price-in",
            "2",
            "--price-out",
            "4",
            "--price-cached",
            "1",
        ]
    )
    (path,) = (tmp_path / "runs").glob(f"*Z-agent-{mode}-retrieval.json")
    assert path.name in capsys.readouterr().out
    data = json.loads(path.read_text())
    assert data["config"] == {
        "mode": mode,
        "model": "test-agent",
        "effort": "high",
        "answer_rule": ANSWER_RULE,
        "endpoint_host": "fake.example",
        "max_turns": 2,
        "price_in": 2,
        "price_out": 4,
        "price_cached": 1,
        "limit": None,
        "workers": 2,
        "source_run": run_file.name,
        "source_config": json.loads(run_file.read_text())["config"],
    }
    rows = data["queries"]
    assert [row["query_id"] for row in rows] == [1, 2, 3]
    assert [row["reason"] for row in rows] == ["model_refused", "turn_limit", None if mode == "normal" else "bad_ref"]
    assert rows[1]["search_queries"] == ["押金", "退租"]
    assert rows[2]["read_ids"] == ([17, 17, 39] if mode == "normal" else [39])
    assert rows[2]["answer_article_ids"] == ([17] if mode == "normal" else [])
    assert rows[2]["citations"] == [
        {"ref": 1, "article_id": 17, "quote": "工资应当按月支付。", "valid": mode == "normal"},
    ]
    assert [row["turns"] for row in rows] == [2, 2, 2]
    assert [row["tool_calls"] for row in rows] == [1, 2, 1]
    assert [row["cached"] for row in rows] == [False, False, True]
    assert [row["seconds"] for row in rows] == [1, 3, 6]
    assert [row["cost"] for row in rows] == pytest.approx([190e-6, 260e-6, 930e-6])
    metrics = data["metrics"]
    assert metrics["num_queries"] == 3 and metrics["call_error_rate"] == 0
    assert metrics["answer_rate"] == (1 / 3 if mode == "normal" else 0)
    assert metrics["model_refusal_rate_among_replies"] == 1 / 2
    assert metrics["valid_citation_rate"] == int(mode == "normal")
    assert (
        metrics["answered_gold_hit_rate"] == metrics["answered_gold_citation_rate"] == (1 if mode == "normal" else None)
    )
    assert metrics["refusal_reasons"] == (
        {"model_refused": 1, "turn_limit": 1}
        if mode == "normal"
        else {"model_refused": 1, "turn_limit": 1, "bad_ref": 1}
    )
    assert metrics["mean_read_gold_recall"] == (0.5 if mode == "normal" else 0)
    assert metrics["answered_with_unread_citation"] == 0
    assert metrics["mean_tool_calls"] == 4 / 3 and metrics["mean_turns"] == 2 and metrics["turn_limit_count"] == 1
    assert metrics["mean_prompt_tokens"] == 450 / 3 and metrics["mean_completion_tokens"] == 160 / 3
    assert metrics["mean_cached_prompt_tokens"] == 150 and metrics["mean_reasoning_tokens"] == 70
    assert metrics["mean_cost"] == pytest.approx(1380e-6 / 3) and metrics["p95_cost"] == pytest.approx(930e-6)
    assert metrics["mean_seconds"] == 10 / 3 and metrics["p95_seconds"] == 6
    assert metrics["calls"] == 2 and metrics["cache_hits"] == 1 and metrics["unknown_token_calls"] == 0
    assert all(call[2] == "high" for call in client.calls)


@pytest.mark.parametrize(("key", "value"), [("corpus_size", 99), ("corpus_sha256", "wrong-hash")])
def test_agent_corpus_mismatch_stops_before_model(
    run_file: Path, raw: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: Any
) -> None:
    source = json.loads(run_file.read_text())
    source["config"][key] = value
    run_file.write_text(json.dumps(source))
    monkeypatch.setattr(agent_eval, "_client_from_env", lambda: pytest.fail("校验失败后仍然创建了客户端"))
    with pytest.raises(SystemExit, match="法条库.*不一致"):
        agent_eval.main(["--run", str(run_file), "--data-dir", str(raw)])


def test_agent_config_reports_missing_env_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("AGENT_BASE_URL", "AGENT_API_KEY", "AGENT_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit, match="AGENT_BASE_URL.*AGENT_API_KEY.*AGENT_MODEL"):
        agent_eval._client_from_env()


def test_p95_uses_nearest_rank() -> None:
    assert p95([float(i) for i in range(20, 0, -1)]) == 19
    assert p95([]) is None


def test_cost_counts_failed_round_and_unknown_usage() -> None:
    args = agent_eval._parse_args(["--run", "x", "--price-in", "2", "--price-out", "10", "--price-cached", "0.1"])
    ok = (100, 20, 50, None)
    # 逐轮相加：(50×2 + 50×0.1 + 20×10) + 失败轮 (120×2 + 240×10)
    assert cost([ok, (120, 240, None, None)], args) == pytest.approx((305 + 2640) / 1e6)
    assert cost([ok, (None, None, None, None)], args) is None


def test_cost_rejects_cached_above_prompt() -> None:
    args = agent_eval._parse_args(["--run", "x", "--price-in", "2", "--price-out", "4", "--price-cached", "1"])
    assert cost([(100, 2, 300, None)], args) is None


def test_prices_all_or_none(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        agent_eval._parse_args(["--run", "x", "--price-in", "2", "--price-out", "4"])
    assert "要么都给" in capsys.readouterr().err
    args = agent_eval._parse_args(["--run", "x"])
    assert cost([(100, 2, None, None)], args) is None


def test_unknown_cache_uses_higher_input_price() -> None:
    args = agent_eval._parse_args(["--run", "x", "--price-in", "1", "--price-out", "4", "--price-cached", "2"])
    # 缓存输入量未知：100 个输入都按较高的 2 美元算，保证是上限。
    assert cost([(100, 10, None, None)], args) == pytest.approx((100 * 2 + 10 * 4) / 1e6)
