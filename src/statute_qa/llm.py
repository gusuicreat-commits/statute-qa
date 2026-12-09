import json
import os
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float
    cached: bool


class ChatClient(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def endpoint(self) -> str: ...

    def complete(self, messages: list[dict[str, str]]) -> Completion: ...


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

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        start = perf_counter()
        payload = {"model": self.model, "messages": messages, "temperature": 0}
        with httpx.Client(timeout=self.timeout, transport=self.transport) as http:
            for attempt in range(2):
                try:
                    response = http.post(self.url, headers=self.headers, json=payload)
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    # 只重试确定没发出去的请求；读超时等情况上游可能已经计费，不重发。
                    if attempt:
                        raise
                    continue
                if response.is_server_error and not attempt:
                    continue
                response.raise_for_status()
                try:
                    return _parse_completion(response.json(), perf_counter() - start)
                except UpstreamFailure:
                    # 中转站把上游 502 包成 200 的普通回复返回，按 5xx 同样重试一次。
                    if attempt:
                        raise
        raise AssertionError("unreachable")


class BadResponse(ValueError):
    """接口返回 200 但内容不可用。"""


class UpstreamFailure(BadResponse):
    """中转站返回 200，但正文是“上游暂时不可用”的错误说明。"""


# 实测（2026-12-09）：中转站在上游 502 时返回 200，正文以这行开头并带 UpstreamResponseCode。
_UPSTREAM_MARKERS = ("AI provider temporarily unavailable", "UpstreamResponseCode:")


def _token(usage: dict[str, Any], key: str) -> int | None:
    value = usage.get(key)
    if value is None or (type(value) is int and value >= 0):
        return value
    raise BadResponse(f"接口返回的 {key} 不是非负整数")


def _parse_completion(data: Any, seconds: float) -> Completion:
    # 写缓存前先核对结构：中转站偶尔返回 200 但内容残缺，这种回复按调用失败处理。
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise BadResponse("接口返回缺少 choices")
    if choices[0].get("finish_reason") == "length":
        raise BadResponse("回复被截断")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise BadResponse("接口返回缺少文本内容")
    if any(marker in content for marker in _UPSTREAM_MARKERS):
        raise UpstreamFailure("中转站报告上游暂时不可用")
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        raise BadResponse("接口返回的 usage 格式不对")
    return Completion(content, _token(usage, "prompt_tokens"), _token(usage, "completion_tokens"), seconds, False)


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

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        # 接口地址进缓存键：换中转站时不会读到上一个接口的回复。地址不含密钥。
        request = json.dumps(
            {"endpoint": self.endpoint, "model": self.model, "messages": messages}, ensure_ascii=False, sort_keys=True
        )
        key = sha256(request.encode()).hexdigest()
        path = self.cache / f"{key}.json"
        with self._guard:
            lock = self._locks.setdefault(key, Lock())
        with lock:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                data["cached"] = True
                return Completion(**data)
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


def client_from_env() -> CachedChatClient:
    keys = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    missing = [key for key in keys if not os.environ.get(key)]
    if missing:
        raise ValueError("请设置环境变量 " + "、".join(missing))
    client = HttpChatClient(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], os.environ["LLM_MODEL"])
    return CachedChatClient(client, Path("data/cache"))
