import json
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from time import perf_counter, sleep

import httpx
import pytest
from fakes import FakeChatClient

from statute_qa.llm import (
    BadResponse,
    CachedChatClient,
    Completion,
    HttpChatClient,
    ToolCall,
    client_from_env,
    load_env,
)

MESSAGES = [{"role": "user", "content": "问题"}]


@pytest.mark.parametrize("first", [200, "connect", "connect-timeout"])
def test_http_success_and_recovery(first: int | str) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-token"
        assert json.loads(request.content) == {"model": "fake", "messages": MESSAGES, "temperature": 0}
        if calls == 1:
            if first == "connect":
                raise httpx.ConnectError("连不上")
            if first == "connect-timeout":
                raise httpx.ConnectTimeout("连接超时")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "回复"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8},
            },
        )

    client = HttpChatClient("https://test.invalid/v1/", "fake-token", "fake", transport=httpx.MockTransport(handle))
    result = client.complete(MESSAGES)
    assert calls == (1 if first == 200 else 2)
    assert result == Completion("回复", 15, 8, result.seconds, False) and result.seconds >= 0


@pytest.mark.parametrize("error", [httpx.ReadTimeout("读取超时"), httpx.RemoteProtocolError("对端断开")])
def test_http_does_not_resend_after_request_was_sent(error: httpx.TransportError) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise error

    client = HttpChatClient("https://test.invalid", "k", "fake", transport=httpx.MockTransport(handle))
    with pytest.raises(type(error)):
        client.complete(MESSAGES)
    assert len(calls) == 1


def test_truncated_reply_is_not_cached(tmp_path: Path) -> None:
    body = {"choices": [{"message": {"content": '{"status": "ans'}, "finish_reason": "length"}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    client = CachedChatClient(HttpChatClient("https://test.invalid", "k", "fake", transport=transport), tmp_path)
    with pytest.raises(BadResponse, match="截断"):
        client.complete(MESSAGES)
    assert not list((tmp_path / "llm").glob("*.json"))


@pytest.mark.parametrize("status", [401, 429, 502, 503, 504])
def test_http_status_error_is_never_resent(status: int) -> None:
    # 5xx 时请求可能已到上游并计费，重发会重复扣费。
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(status)

    client = HttpChatClient("https://test.invalid", "fake-token", "fake", transport=httpx.MockTransport(handle))
    with pytest.raises(httpx.HTTPStatusError, match=str(status)) as exc:
        client.complete(MESSAGES)
    assert "fake-token" not in str(exc.value) and len(calls) == 1


def test_cache_key_and_original_usage(tmp_path: Path) -> None:
    original = Completion("回答", 27, 12, 3.5, False)
    inner = FakeChatClient({"问题": original, "新问题": original})
    client = CachedChatClient(inner, tmp_path)
    assert client.complete(MESSAGES) == original
    # 改动前由原客户端计算的缓存文件名和字段，防止新版本把已有缓存落下。
    path = tmp_path / "llm" / "f0025933aff92fd4041b849ec7089cacd31f03afe0ea1d90c83445aeabfedec1.json"
    assert path.is_file()
    path.write_text(
        json.dumps({"text": "回答", "prompt_tokens": 27, "completion_tokens": 12, "seconds": 3.5, "cached": False}),
        encoding="utf-8",
    )
    fresh_client = CachedChatClient(inner, tmp_path)
    assert fresh_client.complete([{"content": "问题", "role": "user"}]) == replace(original, cached=True)
    assert inner.calls == ["问题"]
    assert client.complete([{"role": "user", "content": "新问题"}]) == original
    inner.model = "other-model"
    assert client.complete(MESSAGES) == original
    inner.endpoint = "https://other.example/v1"
    assert client.complete(MESSAGES) == original
    assert inner.calls == ["问题", "新问题", "问题", "问题"]


@pytest.mark.parametrize("content", [None, "", " \n"])
def test_tool_reply_and_usage_are_round_trip_cached(tmp_path: Path, content: str | None) -> None:
    request_bodies = []
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search", "arguments": '{"query":"工资"}'},
    }
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "法条"},
    ]
    tools: list[dict[str, object]] = [{"type": "function", "function": {"name": "search"}}]

    def handle(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": content, "tool_calls": [tool_call]}, "finish_reason": "tool_calls"}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 64},
                    "completion_tokens_details": {"reasoning_tokens": 30},
                },
            },
        )

    http = HttpChatClient("https://test.invalid", "k", "fake", transport=httpx.MockTransport(handle))
    client = CachedChatClient(http, tmp_path)
    result = client.complete(messages, tools=tools, reasoning_effort="high")
    assert result == Completion(
        content or "", 100, 40, result.seconds, False, (ToolCall("call_1", "search", '{"query":"工资"}'),), 64, 30
    )
    assert request_bodies == [{"model": "fake", "messages": messages, "tools": tools, "reasoning_effort": "high"}]
    assert CachedChatClient(http, tmp_path).complete(messages, tools=tools, reasoning_effort="high") == replace(
        result, cached=True
    )
    assert client.complete(messages, tools=tools, reasoning_effort="low").cached is False
    assert client.complete(messages, tools=tools).cached is False
    assert request_bodies[-1]["temperature"] == 0 and "reasoning_effort" not in request_bodies[-1]
    assert client.complete(messages, tools=[], reasoning_effort="high").cached is False
    altered = [*messages[:-1], messages[-1] | {"content": "不同法条"}]
    assert client.complete(altered, tools=tools, reasoning_effort="high").cached is False
    assert len(request_bodies) == 5


def test_connect_retries_only_once(tmp_path: Path) -> None:
    attempts = []

    def handle(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.path)
        raise httpx.ConnectTimeout("连接超时")

    http = HttpChatClient("https://test.invalid", "k", "fake", transport=httpx.MockTransport(handle))
    with pytest.raises(httpx.ConnectTimeout):
        CachedChatClient(http, tmp_path).complete(MESSAGES, tools=[], reasoning_effort="high")
    assert len(attempts) == 2 and not list((tmp_path / "llm").glob("*.json"))


def test_slow_drip_reply_is_cut_off_by_total_deadline() -> None:
    # 每段数据都在读超时之内到达，但整次调用超过了总时长。
    def drip() -> Iterator[bytes]:
        for _ in range(10):
            sleep(0.02)
            yield b" "

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=drip()))
    client = HttpChatClient("https://test.invalid", "k", "fake", timeout=0.05, transport=transport)
    with pytest.raises(httpx.ReadTimeout):
        client.complete(MESSAGES)


def test_slow_headers_are_cut_off_by_total_deadline() -> None:
    # 上游迟迟不回响应头时，到总时长就放弃，不等到读超时。
    def handle(request: httpx.Request) -> httpx.Response:
        sleep(0.5)
        return httpx.Response(200, json={"choices": [{"message": {"content": "答"}}]})

    client = HttpChatClient("https://test.invalid", "k", "fake", timeout=0.05, transport=httpx.MockTransport(handle))
    start = perf_counter()
    with pytest.raises(httpx.ReadTimeout):
        client.complete(MESSAGES)
    assert perf_counter() - start < 0.3


def test_http_reply_without_usage() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "答"}}]})
    )
    client = HttpChatClient("https://test.invalid", "fake-token", "fake", transport=transport)
    result = client.complete(MESSAGES)
    assert result.text == "答" and result.prompt_tokens is None and result.completion_tokens is None
    assert result.cached_prompt_tokens is None and result.reasoning_tokens is None and result.tool_calls is None


@pytest.mark.parametrize(
    "body",
    [
        {"choices": None},
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"content": " \n"}}]},
        {"choices": [{"message": {"content": "答"}}], "usage": {"prompt_tokens": "42"}},
        {"choices": [{"message": {"content": "答"}}], "usage": {"completion_tokens": -1}},
        {"choices": [{"message": {"content": "答"}}], "usage": "坏"},
    ],
)
def test_http_rejects_unusable_reply(body: object, tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    client = CachedChatClient(HttpChatClient("https://test.invalid", "k", "fake", transport=transport), tmp_path)
    with pytest.raises(BadResponse):
        client.complete(MESSAGES)
    assert not list((tmp_path / "llm").glob("*.json"))


def test_env_file_and_process_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {})
    (tmp_path / ".env").write_text(
        "  # 配置=注释\n\nLLM_MODEL='file-model'\nLLM_API_KEY = \"test=key\"\nLLM_BASE_URL=https://test.invalid\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="LLM_BASE_URL.*LLM_API_KEY.*LLM_MODEL"):
        client_from_env()
    monkeypatch.setenv("LLM_MODEL", "process-model")
    load_env()
    client = client_from_env()
    assert client.model == "process-model" and client.cache == Path("data/cache/llm")
    assert os.environ["LLM_API_KEY"] == "test=key"


def test_relay_upstream_failure_text_is_not_resent_or_cached(tmp_path: Path) -> None:
    calls = []
    failure = "AI provider temporarily unavailable\n----\nUpstreamResponseCode: 502\nModel: fake"

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": failure}}], "usage": {"prompt_tokens": 1}})

    client = CachedChatClient(
        HttpChatClient("https://t.invalid", "k", "fake", transport=httpx.MockTransport(handle)), tmp_path
    )
    with pytest.raises(BadResponse, match="上游"):
        client.complete(MESSAGES)
    assert len(calls) == 1 and not list((tmp_path / "llm").glob("*.json"))


def test_bad_response_carries_reported_usage() -> None:
    from statute_qa.llm import _parse_completion

    data = {
        "choices": [{"finish_reason": "length", "message": {"content": "半截"}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 5}},
    }
    with pytest.raises(BadResponse) as caught:
        _parse_completion(data, 0.1)
    assert caught.value.usage == (9, 7, None, 5)
    with pytest.raises(BadResponse) as caught:
        _parse_completion({"choices": []}, 0.1)
    assert caught.value.usage is None


def test_cached_tokens_read_from_either_format() -> None:
    from statute_qa.llm import _parse_completion

    def data(usage: object) -> dict[str, object]:
        return {"choices": [{"finish_reason": "stop", "message": {"content": "好"}}], "usage": usage}

    top = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_cache_hit_tokens": 800}
    assert _parse_completion(data(top), 0.1).cached_prompt_tokens == 800
    both = top | {"prompt_tokens_details": {"cached_tokens": 800}}
    assert _parse_completion(data(both), 0.1).cached_prompt_tokens == 800
    with pytest.raises(BadResponse, match="不一致"):
        _parse_completion(data(top | {"prompt_tokens_details": {"cached_tokens": 700}}), 0.1)
