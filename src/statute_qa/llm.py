import json
import os
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Protocol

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
        self.url = base_url.rstrip("/") + "/chat/completions"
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
                except httpx.TransportError:
                    if attempt:
                        raise
                    continue
                if not response.is_server_error or attempt:
                    response.raise_for_status()
                    break
        data = response.json()
        usage = data.get("usage") or {}
        content = data["choices"][0]["message"].get("content")
        return Completion(
            text=content if isinstance(content, str) else "",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            seconds=perf_counter() - start,
            cached=False,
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

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        request = json.dumps({"model": self.model, "messages": messages}, ensure_ascii=False, sort_keys=True)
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
