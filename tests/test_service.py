import json
from pathlib import Path

import httpx
import pytest
from fakes import FakeAgentClient, FakeChatClient
from fastapi.testclient import TestClient

from statute_qa.agent import AgentTools
from statute_qa.answer import ANSWER_RULE
from statute_qa.data import Article
from statute_qa.llm import Completion
from statute_qa.retrieve.base import Hit
from statute_qa.retrieve.bm25 import BM25Retriever
from statute_qa.service import Pipeline, Prices, Stage, create_app

_REPEALED = Article(90, "最高人民法院关于适用《担保法》若干问题的解释第三十九条", "工资应当按月支付。")
_PRICES = Prices(1.0, 2.0, 0.5)


class FixedOrder:
    """按给定顺序返回法条，不管问题是什么。"""

    name = "fixed-order"

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.calls: list[tuple[list[str], int]] = []

    def search_batch(self, queries: list[str], k: int) -> list[list[Hit]]:
        self.calls.append((queries, k))
        return [[Hit(i, 1.0) for i in self.ids[:k]] for _ in queries]


def _reply(
    answer: str,
    citations: list[dict[str, object]],
    *,
    missing_facts: list[str] | None = None,
    missing_law: list[str] | None = None,
    cached: int | None = 4,
) -> Completion:
    body = {
        "answer": answer,
        "citations": citations,
        "missing_facts": missing_facts or [],
        "missing_law": missing_law or [],
    }
    return Completion(json.dumps(body, ensure_ascii=False), 100, 20, 1.0, False, None, cached)


_REFUSED = _reply("", [], missing_law=["工资支付期限的规定"])


@pytest.fixture
def corpus(articles: list[Article]) -> list[Article]:
    return [*articles, _REPEALED]


def _pipeline(
    corpus: list[Article], tmp_path: Path, fixed: FakeChatClient, agent: FakeAgentClient | None = None
) -> Pipeline:
    tools = AgentTools(BM25Retriever(corpus, tmp_path), corpus) if agent else None
    return Pipeline(
        corpus,
        FixedOrder([90, 17, 24, 39, 55, 73]),
        Stage(fixed, "low", _PRICES),
        Stage(agent, "high", _PRICES) if agent else None,
        tools,
        log_path=tmp_path / "logs" / "requests.jsonl",
    )


def test_fixed_answer_skips_repealed_and_logs_without_answer(corpus: list[Article], tmp_path: Path) -> None:
    reply = _reply(
        "工资要按月支付[1]，也不得拖欠[1]。",
        [
            {"ref": 1, "quote": "工资应当按月支付。"},
            {"ref": 1, "quote": "不得拖欠工资。"},
            {"ref": 2, "quote": "没有这句"},
        ],
    )
    fixed = FakeChatClient({"工资怎么付？": reply})
    pipeline = _pipeline(corpus, tmp_path, fixed)
    result = pipeline.ask("工资怎么付？")
    assert result["status"] == "answered" and result["route"] == "fixed" and result["reason"] is None
    assert [c["article_id"] for c in result["candidates"]] == [17, 24, 39, 55, 73]
    assert result["citations"] == [
        {
            "ref": 1,
            "article_id": 17,
            "law": "劳动法工资条款",
            "quote": q,
            "content": "工资应当按月支付。\n不得拖欠工资。",
        }
        for q in ["工资应当按月支付。", "不得拖欠工资。"]
    ]
    assert fixed.efforts == ["low"]
    # (100-4)*1 + 4*0.5 + 20*2 = 138 个“百万分之一美元”
    assert result["cost_usd"] == pytest.approx(138e-6)
    assert result["stages"]["fixed"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cost_usd": pytest.approx(138e-6),
        "cost_upper_bound": False,
        "status": "answered",
    }
    assert result["timings"]["agent"] is None and result["answer_rule"] == ANSWER_RULE
    (line,) = (tmp_path / "logs" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    logged = json.loads(line)
    assert logged["id"] == result["id"] and logged["question"] == "工资怎么付？"
    assert "answer" not in logged and "citations" not in logged


def test_conditional_answer_stays_with_fixed_stage(corpus: list[Article], tmp_path: Path) -> None:
    reply = _reply(
        "按月支付的话应当足额支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}], missing_facts=["约定的发薪日"]
    )
    agent = FakeAgentClient({})
    result = _pipeline(corpus, tmp_path, FakeChatClient({"工资？": reply}), agent).ask("工资？")
    assert result["status"] == "conditional" and result["route"] == "fixed"
    assert result["missing_facts"] == ["约定的发薪日"] and agent.calls == []


@pytest.mark.parametrize("first", [_REFUSED, httpx.ConnectError("断开")])
def test_fixed_refusal_or_error_hands_off_to_agent(
    corpus: list[Article], tmp_path: Path, first: Completion | Exception
) -> None:
    final = _reply(
        "遗产由继承人继承[4]。",
        [{"ref": 4, "article_id": 24, "quote": "遗产由继承人继承。"}],
        cached=None,
    )
    agent = FakeAgentClient({"遗产归谁？": [final]})
    result = _pipeline(corpus, tmp_path, FakeChatClient({"遗产归谁？": first}), agent).ask("遗产归谁？")
    assert result["status"] == "answered" and result["route"] == "agent"
    assert result["citations"] == [
        {
            "ref": 4,
            "article_id": 24,
            "law": "继承条款",
            "quote": "遗产由继承人继承。",
            "content": "继承开始后，遗产由继承人继承。",
        }
    ]
    assert agent.calls[0][2] == "high"
    assert result["stages"]["agent"]["cost_upper_bound"] is True
    if isinstance(first, Exception):
        # 连接失败拿不到用量，这一段的花费未知，合计也未知。
        assert result["stages"]["fixed"]["status"] == "failed" and result["cost_usd"] is None
    else:
        assert result["stages"]["fixed"]["status"] == "refused"
        # 固定流程 138，强模型缓存用量未知按全价：100*1 + 20*2 = 140
        assert result["cost_usd"] == pytest.approx(278e-6)


def test_without_agent_refusal_is_returned(corpus: list[Article], tmp_path: Path) -> None:
    result = _pipeline(corpus, tmp_path, FakeChatClient({"工资？": _REFUSED})).ask("工资？")
    assert result["status"] == "refused" and result["route"] == "fixed"
    assert result["missing_law"] == ["工资支付期限的规定"] and result["citations"] == []
    assert "agent" not in result["stages"]


def test_agent_stage_needs_tools(corpus: list[Article], tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Pipeline(corpus, FixedOrder([17]), Stage(FakeChatClient({})), Stage(FakeAgentClient({})))


def test_api_validates_question_and_serves_pages(corpus: list[Article], tmp_path: Path) -> None:
    reply = _reply("工资要按月支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}])
    fixed = FakeChatClient({"工资怎么付？": reply})
    summary = tmp_path / "summary.json"
    client = TestClient(create_app(_pipeline(corpus, tmp_path, fixed), summary))

    assert client.post("/api/ask", json={"question": "  工资怎么付？\n"}).json()["status"] == "answered"
    assert fixed.calls == ["工资怎么付？"]
    for question in ["", "   ", "问" * 501]:
        assert client.post("/api/ask", json={"question": question}).status_code == 422
    assert len(fixed.calls) == 1

    assert client.get("/api/results").status_code == 404
    summary.write_text('{"sections": []}', encoding="utf-8")
    assert client.get("/api/results").json() == {"sections": []}

    for path, marker in [("/", "/api/ask"), ("/results", "/api/results"), ("/static/style.css", "--accent")]:
        response = client.get(path)
        assert response.status_code == 200 and marker in response.text
