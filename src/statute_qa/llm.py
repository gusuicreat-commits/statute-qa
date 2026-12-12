import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float
    cached: bool
    tool_calls: tuple[ToolCall, ...] | None = None
    cached_prompt_tokens: int | None = None
    reasoning_tokens: int | None = None


class ChatClient(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def endpoint(self) -> str: ...

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
        reasoning_effort: str | None = None,
    ) -> Completion: ...


class HttpChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.endpoint = base_url.rstrip("/")
        self.url = self.endpoint + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.model = model
        self.timeout = timeout
        self.transport = transport

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
        reasoning_effort: str | None = None,
    ) -> Completion:
        start = perf_counter()
        payload: dict[str, object] = {"model": self.model, "messages": [dict(m) for m in messages]}
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["temperature"] = 0
        if tools is not None:
            payload["tools"] = tools
        # 读超时只管两次收到数据的间隔，上游迟迟不回或一点一点往回吐时，整次调用会一直拖着
        # （评测里出现过单题 574 秒）。所以从发请求起再卡一个总时长，到点就放弃这次调用、按读超时处理；
        # 后台那次请求收到下一段数据时发现超时就自己断开，最晚再过一个读超时也会结束。
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            body = pool.submit(self._send, payload).result(timeout=self.timeout)
        except TimeoutError:
            raise httpx.ReadTimeout("整次调用超过时限") from None
        finally:
            pool.shutdown(wait=False)
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise BadResponse("接口返回的正文不是 JSON") from exc
        return _parse_completion(data, perf_counter() - start)

    def _send(self, payload: dict[str, object]) -> bytes:
        deadline = perf_counter() + self.timeout
        with httpx.Client(timeout=self.timeout, transport=self.transport) as http:
            try:
                return self._read(http, payload, deadline)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # 只重试确定没发出去的请求。请求一旦发出（读超时、断开、5xx、中转站报上游失败），
                # 上游可能已经计费，一律不重发：这题记为调用失败且不缓存，重跑评测时再补。
                return self._read(http, payload, deadline)

    def _read(self, http: httpx.Client, payload: dict[str, object], deadline: float) -> bytes:
        with http.stream("POST", self.url, headers=self.headers, json=payload) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                body += chunk
                if perf_counter() > deadline:
                    raise httpx.ReadTimeout("整次调用超过时限", request=response.request)
            return bytes(body)


class BadResponse(ValueError):
    """接口返回 200 但内容不可用。usage 是接口仍然报告了的用量（输入、输出、缓存输入、推理），
    多轮调用时用来把失败这一轮也算进花费；拿不到就是 None。"""

    usage: tuple[int | None, int | None, int | None, int | None] | None = None


# 实测（2026-12-09）：中转站在上游 502 时返回 200，正文以这行开头并带 UpstreamResponseCode。
_UPSTREAM_MARKERS = ("AI provider temporarily unavailable", "UpstreamResponseCode:")


def _token(usage: dict[str, Any], key: str) -> int | None:
    value = usage.get(key)
    if value is None or (type(value) is int and value >= 0):
        return value
    raise BadResponse(f"接口返回的 {key} 不是非负整数")


def _token_detail(usage: dict[str, Any], details_key: str, key: str) -> int | None:
    details = usage.get(details_key)
    if details is None:
        return None
    if not isinstance(details, dict):
        raise BadResponse(f"接口返回的 {details_key} 格式不对")
    return _token(details, key)


def _cached_tokens(usage: dict[str, Any]) -> int | None:
    """缓存命中的输入 token。OpenAI 格式放在 prompt_tokens_details.cached_tokens，
    DeepSeek 等放在顶层 prompt_cache_hit_tokens；两处都报且不一致时按坏回复处理。"""
    nested = _token_detail(usage, "prompt_tokens_details", "cached_tokens")
    top = _token(usage, "prompt_cache_hit_tokens")
    if nested is not None and top is not None and nested != top:
        raise BadResponse("接口两处报告的缓存输入 token 不一致")
    return nested if nested is not None else top


def _parse_tool_calls(raw: Any) -> tuple[ToolCall, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise BadResponse("接口返回的 tool_calls 格式不对")
    calls = []
    for call in raw:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(call.get("id"), str):
            raise BadResponse("接口返回的工具调用缺少 id 或 function")
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, str):
            raise BadResponse("接口返回的工具调用缺少 name 或 arguments")
        calls.append(ToolCall(call["id"], name, arguments))
    return tuple(calls) if calls else None


def _reported_usage(data: Any) -> tuple[int | None, int | None, int | None, int | None] | None:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    try:
        return (
            _token(usage, "prompt_tokens"),
            _token(usage, "completion_tokens"),
            _cached_tokens(usage),
            _token_detail(usage, "completion_tokens_details", "reasoning_tokens"),
        )
    except BadResponse:
        return None


def _parse_completion(data: Any, seconds: float) -> Completion:
    try:
        return _parse_checked(data, seconds)
    except BadResponse as exc:
        # 回复不可用（例如被截断）时上游照样计费，把接口报告的用量带出去。
        exc.usage = _reported_usage(data)
        raise


def _parse_checked(data: Any, seconds: float) -> Completion:
    # 写缓存前先核对结构：中转站偶尔返回 200 但内容残缺，这种回复按调用失败处理。
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise BadResponse("接口返回缺少 choices")
    if choices[0].get("finish_reason") == "length":
        raise BadResponse("回复被截断")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    calls = _parse_tool_calls(message.get("tool_calls")) if isinstance(message, dict) else None
    if content is None and calls:
        content = ""
    if not isinstance(content, str) or (not content.strip() and not calls):
        raise BadResponse("接口返回缺少文本内容")
    if any(marker in content for marker in _UPSTREAM_MARKERS):
        raise BadResponse("中转站报告上游暂时不可用")
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        raise BadResponse("接口返回的 usage 格式不对")
    return Completion(
        content,
        _token(usage, "prompt_tokens"),
        _token(usage, "completion_tokens"),
        seconds,
        False,
        calls,
        _cached_tokens(usage),
        _token_detail(usage, "completion_tokens_details", "reasoning_tokens"),
    )


class CachedChatClient:
    def __init__(self, inner: ChatClient, cache_dir: str | Path) -> None:
        self.inner = inner
        self.cache = Path(cache_dir) / "llm"
        self.cache.mkdir(parents=True, exist_ok=True)
        self._guard = Lock()
        self._locks: dict[str, Lock] = {}

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def endpoint(self) -> str:
        return self.inner.endpoint

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: list[dict[str, object]] | None = None,
        reasoning_effort: str | None = None,
    ) -> Completion:
        # 接口地址进缓存键：换中转站时不会读到上一个接口的回复。地址不含密钥。
        request_data: dict[str, object] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "messages": [dict(m) for m in messages],
        }
        if tools is not None:
            request_data["tools"] = tools
        if reasoning_effort:
            request_data["reasoning_effort"] = reasoning_effort
        request = json.dumps(request_data, ensure_ascii=False, sort_keys=True)
        key = sha256(request.encode()).hexdigest()
        path = self.cache / f"{key}.json"
        with self._guard:
            lock = self._locks.setdefault(key, Lock())
        with lock:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                data["cached"] = True
                if data.get("tool_calls"):
                    data["tool_calls"] = tuple(ToolCall(**call) for call in data["tool_calls"])
                return Completion(**data)
            if tools is not None or reasoning_effort:
                result = self.inner.complete(messages, tools=tools, reasoning_effort=reasoning_effort)
            else:
                result = self.inner.complete(messages)
            with TemporaryDirectory(dir=self.cache) as tmp:
                staged = Path(tmp) / path.name
                staged.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
                staged.replace(path)
            return result


def load_env(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if not sep or not key.strip() or key.startswith("#"):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def http_client_from_env() -> HttpChatClient:
    keys = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    missing = [key for key in keys if not os.environ.get(key)]
    if missing:
        raise ValueError("请设置环境变量 " + "、".join(missing))
    return HttpChatClient(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], os.environ["LLM_MODEL"])


def client_from_env() -> CachedChatClient:
    return CachedChatClient(http_client_from_env(), Path("data/cache"))
