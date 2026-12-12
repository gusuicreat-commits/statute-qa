import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
import pytest
from fakes import FakeAgentClient, FakeChatClient
from fastapi.testclient import TestClient

from statute_qa.agent import AgentTools
from statute_qa.answer import ANSWER_RULE
from statute_qa.data import Article
from statute_qa.llm import Completion, ToolCall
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


# 模型写了一段结论又说缺核心法条：判为不答，正文不能给用户看。
_REFUSED = _reply(
    "大概应当按月支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}], missing_law=["工资支付期限的规定"]
)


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
    if os.name == "posix":
        assert (tmp_path / "logs").stat().st_mode & 0o777 == 0o700
        assert (tmp_path / "logs" / "requests.jsonl").stat().st_mode & 0o777 == 0o600


def test_log_path_checked_at_start_and_write_failure_keeps_answer(
    corpus: list[Article], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(OSError):
        Pipeline(corpus, FixedOrder([17]), Stage(FakeChatClient({})), log_path=tmp_path)
    reply = _reply("工资要按月支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}])
    pipeline = _pipeline(corpus, tmp_path, FakeChatClient({"工资？": reply}))
    log = tmp_path / "logs" / "requests.jsonl"
    log.unlink()
    log.mkdir()
    assert pipeline.ask("工资？")["status"] == "answered"
    assert "请求记录写入失败" in capsys.readouterr().err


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
    assert result["missing_law"] == ["工资支付期限的规定"] and result["answer"] == ""
    assert "agent" not in result["stages"]


def test_agent_timeout_after_a_round_makes_cost_unknown(corpus: list[Article], tmp_path: Path) -> None:
    search = Completion("", 50, 5, 1.0, False, (ToolCall("a", "search", '{"query":"工资"}'),), 0)
    agent = FakeAgentClient({"工资？": [search, httpx.ReadTimeout("超时")]})
    result = _pipeline(corpus, tmp_path, FakeChatClient({"工资？": _REFUSED}), agent).ask("工资？")
    assert result["status"] == "failed" and result["route"] == "agent"
    # 第一轮的用量已知，但超时那一轮发出去了却拿不到用量，整段和整题都只能记未知。
    assert result["stages"]["agent"]["cost_usd"] is None and result["stages"]["agent"]["prompt_tokens"] is None
    assert result["cost_usd"] is None


def test_agent_stage_needs_tools(corpus: list[Article], tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Pipeline(corpus, FixedOrder([17]), Stage(FakeChatClient({})), Stage(FakeAgentClient({})))


def test_api_validates_question_and_serves_pages(corpus: list[Article], tmp_path: Path) -> None:
    reply = _reply("工资要按月支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}])
    fixed = FakeChatClient({"工资怎么付？": reply})
    summary = tmp_path / "summary.json"
    client = TestClient(base_url="http://127.0.0.1:8000", app=create_app(_pipeline(corpus, tmp_path, fixed), summary))

    assert client.post("/api/ask", json={"question": "  工资怎么付？\n"}).json()["status"] == "answered"
    assert fixed.calls == ["工资怎么付？"]
    for question in ["", "   ", "问" * 501]:
        assert client.post("/api/ask", json={"question": question}).status_code == 422
    assert len(fixed.calls) == 1
    # 首尾空白不占 500 字的额度。
    long = "问" * 500
    fixed.replies[long] = reply
    assert client.post("/api/ask", json={"question": f" {long} "}).status_code == 200

    assert client.get("/api/results").status_code == 404
    summary.write_text('{"sections": []}', encoding="utf-8")
    assert client.get("/api/results").json() == {"sections": []}

    for path, marker in [("/", "/api/ask"), ("/results", "/api/results"), ("/static/style.css", "--accent")]:
        response = client.get(path)
        assert response.status_code == 200 and marker in response.text


class BlockingClient(FakeChatClient):
    """第一次调用卡住，直到测试放行；用来模拟正在等模型的问答。"""

    def __init__(self, replies: dict[str, Completion | Exception]) -> None:
        super().__init__(replies)
        self.entered = threading.Event()
        self.release = threading.Event()

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
        reasoning_effort: str | None = None,
    ) -> Completion:
        self.entered.set()
        assert self.release.wait(5)
        return super().complete(messages, tools=tools, reasoning_effort=reasoning_effort)


def test_pages_respond_while_a_question_is_running(corpus: list[Article], tmp_path: Path) -> None:
    reply = _reply("工资要按月支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}])
    fixed = BlockingClient({"工资？": reply})
    summary = tmp_path / "summary.json"
    summary.write_text('{"sections": []}', encoding="utf-8")
    client = TestClient(base_url="http://127.0.0.1:8000", app=create_app(_pipeline(corpus, tmp_path, fixed), summary))
    answers: list[int] = []
    worker = threading.Thread(
        target=lambda: answers.append(client.post("/api/ask", json={"question": "工资？"}).status_code)
    )
    worker.start()
    try:
        assert fixed.entered.wait(5)
        assert client.get("/api/results").status_code == 200
        assert client.get("/").status_code == 200
    finally:
        fixed.release.set()
        worker.join(5)
    assert answers == [200]


def test_oversized_body_is_rejected_before_parsing(corpus: list[Article], tmp_path: Path) -> None:
    client = TestClient(
        create_app(_pipeline(corpus, tmp_path, FakeChatClient({})), tmp_path / "s.json"), base_url="http://127.0.0.1"
    )
    padded = json.dumps({"question": "工资？", "extra": "x" * 9000})
    response = client.post("/api/ask", content=padded, headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert client.post("/api/ask", content="不是 JSON").status_code == 415
    as_json = {"Content-Type": "application/json"}
    assert client.post("/api/ask", content="不是 JSON", headers=as_json).status_code == 422
    # 不是合法 UTF-8 的请求体也只回 422，不能变成 500。
    assert client.post("/api/ask", content=b'{"question": "\xff"}', headers=as_json).status_code == 422
    # 跨站网页能直接发的纯文本请求，即使内容是合法 JSON 也不收。
    plain = {"Content-Type": "text/plain"}
    assert client.post("/api/ask", content='{"question": "工资？"}', headers=plain).status_code == 415


def test_only_local_host_names_are_accepted(corpus: list[Article], tmp_path: Path) -> None:
    app = create_app(_pipeline(corpus, tmp_path, FakeChatClient({})), tmp_path / "summary.json")
    assert TestClient(app, base_url="http://localhost:8000").get("/").status_code == 200
    # 外部网站把自己的域名解析到本机来调接口时，Host 是它自己的域名。
    evil = TestClient(app, base_url="http://evil.example:8000")
    assert evil.post("/api/ask", json={"question": "工资？"}).status_code == 400


def test_too_many_pending_questions_get_503(corpus: list[Article], tmp_path: Path) -> None:
    reply = _reply("工资要按月支付[1]。", [{"ref": 1, "quote": "工资应当按月支付。"}])
    fixed = BlockingClient({"工资？": reply})
    client = TestClient(
        base_url="http://127.0.0.1:8000",
        app=create_app(_pipeline(corpus, tmp_path, fixed), tmp_path / "summary.json", max_pending=1),
    )
    answers: list[int] = []
    worker = threading.Thread(
        target=lambda: answers.append(client.post("/api/ask", json={"question": "工资？"}).status_code)
    )
    worker.start()
    try:
        assert fixed.entered.wait(5)
        busy = client.post("/api/ask", json={"question": "工资？"})
        assert busy.status_code == 503 and "稍后" in busy.json()["detail"]
    finally:
        fixed.release.set()
        worker.join(5)
    assert answers == [200]
    # 前一个答完后名额释放，新的问题照常处理。
    assert client.post("/api/ask", json={"question": "工资？"}).status_code == 200
