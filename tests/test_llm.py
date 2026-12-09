import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import httpx
import pytest
from fakes import FakeChatClient

from statute_qa.llm import CachedChatClient, Completion, HttpChatClient, client_from_env, load_env

MESSAGES = [{"role": "user", "content": "问题"}]


@pytest.mark.parametrize("first", [200, 502, "disconnect", "timeout"])
def test_http_success_and_recovery(first: int | str) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake-token"
        assert json.loads(request.content) == {"model": "fake", "messages": MESSAGES, "temperature": 0}
        if calls == 1:
            if first == "disconnect":
                raise httpx.RemoteProtocolError("对端断开")
            if first == "timeout":
                raise httpx.ReadTimeout("读取超时")
            if first == 502:
                return httpx.Response(502)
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


@pytest.mark.parametrize(("status", "count"), [(401, 1), (429, 1), (503, 2)])
def test_http_status_error(status: int, count: int) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(status)

    client = HttpChatClient("https://test.invalid", "fake-token", "fake", transport=httpx.MockTransport(handle))
    with pytest.raises(httpx.HTTPStatusError, match=str(status)) as exc:
        client.complete(MESSAGES)
    assert "fake-token" not in str(exc.value) and len(calls) == count


def test_cache_key_and_original_usage(tmp_path: Path) -> None:
    original = Completion("回答", 27, 12, 3.5, False)
    inner = FakeChatClient({"问题": original, "新问题": original})
    client = CachedChatClient(inner, tmp_path)
    assert client.complete(MESSAGES) == original
    key = sha256(json.dumps({"model": inner.model, "messages": MESSAGES}, ensure_ascii=False, sort_keys=True).encode())
    assert (tmp_path / "llm" / f"{key.hexdigest()}.json").is_file()
    fresh_client = CachedChatClient(inner, tmp_path)
    assert fresh_client.complete([{"content": "问题", "role": "user"}]) == replace(original, cached=True)
    assert inner.calls == ["问题"]
    assert client.complete([{"role": "user", "content": "新问题"}]) == original
    inner.model = "other-model"
    assert client.complete(MESSAGES) == original
    assert inner.calls == ["问题", "新问题", "问题"]


def test_http_empty_reply_without_usage() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": None}}]})
    )
    client = HttpChatClient("https://test.invalid", "fake-token", "fake", transport=transport)
    result = client.complete(MESSAGES)
    assert result.text == "" and result.prompt_tokens is None and result.completion_tokens is None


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
