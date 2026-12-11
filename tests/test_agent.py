import json
from pathlib import Path

import httpx
import pytest
from fakes import FakeAgentClient

from statute_qa.agent import AgentTools, answer_question
from statute_qa.data import Article
from statute_qa.llm import BadResponse, CachedChatClient, Completion, ToolCall
from statute_qa.retrieve.bm25 import BM25Retriever

_REPEALED = Article(90, "最高人民法院关于适用《担保法》若干问题的解释第三十九条", "工资应当按月支付。")
_QUOTE = "工资应当按月支付。"


@pytest.fixture
def tools(articles: list[Article], tmp_path: Path) -> AgentTools:
    articles = [*articles, _REPEALED]
    return AgentTools(BM25Retriever(articles, tmp_path), articles)


def _reply(*citations: tuple[int, object, str], answer: str = "应当支付[1]。") -> Completion:
    text = json.dumps(
        {
            "answer": answer,
            "citations": [{"ref": ref, "article_id": i, "quote": quote} for ref, i, quote in citations],
            "missing_facts": [],
            "missing_law": [],
        }
    )
    return Completion(text, 30, 15, 3, False)


def test_tool_search_fills_limit_and_read_checks_visibility(tmp_path: Path) -> None:
    body = "拖欠工资。" * 30
    articles = [_REPEALED, *[Article(i, "工资", body) for i in range(1, 22)]]
    agent_tools = AgentTools(BM25Retriever(articles, tmp_path), articles)
    first = agent_tools.search("工资")
    assert len(first) == 10
    hidden = next(a.id for a in articles if a.id == first[0]["id"])
    hits = agent_tools.search("工资", 50, excluded_ids=frozenset({hidden}))
    assert len(hits) == 20
    assert {h["id"] for h in hits} == set(range(1, 22)) - {hidden}
    assert all(hit["name"] == "工资" and hit["content"] == body[:80] for hit in hits)
    visible = next(a.id for a in articles if a.id == hits[0]["id"])
    results = agent_tools.read([visible, hidden, 90, 999, visible], excluded_ids=frozenset({hidden}))
    assert results[0] == results[-1] == {"id": visible, "name": "工资", "content": body}
    assert results[1:4] == [{"id": i, "error": f"法条 {i} 不存在"} for i in [hidden, 90, 999]]
    assert "最多读取 5 条" in str(agent_tools.read([visible] * 6)[0]["error"])


def test_agent_search_and_read_then_answer_replays_every_turn(tools: AgentTools, tmp_path: Path) -> None:
    search = Completion("", 10, 4, 1, False, (ToolCall("a", "search", '{"query":"工资"}'),), 5, 2)
    read = Completion("", 20, 6, 2, False, (ToolCall("b", "read", '{"ids":[17,999,24,17]}'),))
    final = _reply((3, 17, _QUOTE), (3, 17, "不得拖欠工资。"), answer="应当支付[3]。")
    inner = FakeAgentClient({"工资怎么付？": [search, read, final]})
    client = CachedChatClient(inner, tmp_path)
    first = answer_question(client, "工资怎么付？", tools, reasoning_effort="high")
    assert first.checked.answered and first.checked.valid_refs == (3, 3)
    assert first.search_queries == ["工资"] and first.read_ids == [17, 24, 17]
    assert first.article_ids_by_ref == {3: 17} and first.citation_article_ids == [17, 17]
    assert len(inner.calls) == 3 and all(call[1] and call[2] == "high" for call in inner.calls)
    assert inner.calls[1][0][-2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "search", "arguments": '{"query":"工资"}'}}
        ],
    }
    tools_messages = [m for m in inner.calls[2][0] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools_messages] == ["a", "b"]
    assert json.loads(str(tools_messages[0]["content"]))[0]["id"] == 17
    assert json.loads(str(tools_messages[1]["content"]))[1] == {"id": 999, "error": "法条 999 不存在"}
    repeated = answer_question(CachedChatClient(inner, tmp_path), "工资怎么付？", tools, reasoning_effort="high")
    assert repeated.checked == first.checked and repeated.read_ids == first.read_ids
    assert len(inner.calls) == 3
    assert [c.seconds for c in repeated.completions] == [1, 2, 3]
    assert all(c.cached for c in repeated.completions)


def test_bad_tool_arguments_return_errors_and_model_can_continue(tools: AgentTools) -> None:
    args = [
        ("search", "{"),
        ("search", "[]"),
        ("search", '{"query":123}'),
        ("search", '{"query":"工资","limit":true}'),
        ("search", '{"query":"工资","limit":0}'),
        ("read", '{"ids":"17"}'),
        ("read", '{"ids":[true]}'),
        ("read", '{"ids":[17,17,17,17,17,17]}'),
        ("unknown", "{}"),
    ]
    calls = tuple(ToolCall(str(i), name, raw) for i, (name, raw) in enumerate(args))
    client = FakeAgentClient({"题": [Completion("", None, None, 1, False, calls), _reply((1, 17, _QUOTE))]})
    result = answer_question(client, "题", tools)
    results = client.calls[-1][0][-len(args) :]
    assert all(m["role"] == "tool" and "error" in json.loads(str(m["content"])) for m in results)
    assert [m["tool_call_id"] for m in results] == [c.id for c in calls]
    assert result.checked.answered and result.search_queries == [] and result.read_ids == []


@pytest.mark.parametrize(
    ("citations", "hidden", "reason"),
    [
        ([(1, 17, _QUOTE)], [], None),
        ([(1, 17, "篡改过的法条摘录")], [], "no_valid_citation"),
        ([(1, 17, _QUOTE)], [17], "bad_ref"),
        ([(1, 90, _QUOTE)], [], "bad_ref"),
        ([(1, 999, _QUOTE)], [], "bad_ref"),
        ([(1, 17, _QUOTE), (1, 24, "继承开始后，遗产由继承人继承。")], [], "bad_ref"),
        ([(1, True, _QUOTE)], [], "format_error"),
        ([(0, 17, _QUOTE)], [], "bad_ref"),
    ],
)
def test_citations_use_corpus_and_respect_visibility(
    tools: AgentTools, citations: list[tuple[int, object, str]], hidden: list[int], reason: str | None
) -> None:
    client = FakeAgentClient({"题": [_reply(*citations)]})
    result = answer_question(client, "题", tools, excluded_ids=frozenset(hidden))
    assert result.checked.answered is (reason is None) and result.checked.reason == reason
    assert result.read_ids == []
    if reason == "bad_ref":
        assert result.checked.invalid_citations == len(citations) and not result.checked.valid_refs


def test_max_turns_limits_calls(tools: AgentTools) -> None:
    search = Completion("", 10, 2, 1, False, (ToolCall("a", "search", '{"query":"工资"}'),))
    client = FakeAgentClient({"题": [search, search]})
    result = answer_question(client, "题", tools, max_turns=2)
    assert result.checked.reason == "turn_limit" and not result.checked.answered
    assert len(client.calls) == 2 and result.search_queries == ["工资", "工资"]


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("断连"), httpx.ReadTimeout("超时"), httpx.HTTPError("502"), BadResponse("缺少正文")]
)
def test_call_error_preserves_previous_rounds(tools: AgentTools, error: Exception) -> None:
    read = Completion("", 10, 2, 1, True, (ToolCall("a", "read", '{"ids":[17]}'),))
    client = FakeAgentClient({"题": [read, error]})
    result = answer_question(client, "题", tools)
    assert result.checked.reason == "call_error" and not result.checked.answered
    # 第二轮失败，读到的法条没送到模型手里，不算读到。
    assert result.read_ids == [] and result.unsent_read_ids == [17] and result.completions == [read]
    assert result.failed_seconds is not None and result.failed_seconds >= 0


def test_failed_round_keeps_reported_usage(tools: AgentTools) -> None:
    read = Completion("", 10, 2, 1, False, (ToolCall("a", "read", '{"ids":[17]}'),))
    truncated = BadResponse("回复被截断")
    truncated.usage = (120, 240, 20, 200)
    client = FakeAgentClient({"题": [read, truncated]})
    result = answer_question(client, "题", tools)
    assert result.checked.reason == "call_error" and result.failed_usage == (120, 240, 20, 200)
    client = FakeAgentClient({"题": [read, httpx.HTTPError("502")]})
    assert answer_question(client, "题", tools).failed_usage is None


def test_reads_count_only_after_sent_to_model(tools: AgentTools) -> None:
    read = Completion("", 10, 2, 1, False, (ToolCall("a", "read", '{"ids":[17]}'),))
    result = answer_question(FakeAgentClient({"题": [read]}), "题", tools, max_turns=1)
    assert result.checked.reason == "turn_limit" and result.read_ids == [] and result.unsent_read_ids == [17]


def test_reads_count_when_failed_round_reports_usage(tools: AgentTools) -> None:
    read = Completion("", 10, 2, 1, False, (ToolCall("a", "read", '{"ids":[17]}'),))
    truncated = BadResponse("回复被截断")
    truncated.usage = (120, 240, None, None)
    result = answer_question(FakeAgentClient({"题": [read, truncated]}), "题", tools)
    assert result.checked.reason == "call_error" and result.read_ids == [17] and result.unsent_read_ids == []
