"""问答接口和评测结果页：便宜模型按前 5 条候选先答，答不了的交给强模型自己查（和评测里的分级一致）。"""

import argparse
import asyncio
import json
import math
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints, ValidationError

from .agent import AgentTools
from .agent import answer_question as agent_answer
from .answer import ANSWER_RULE, Checked
from .answer import answer_question as fixed_answer
from .data import Article, load_corpus
from .llm import BadResponse, ChatClient, Completion, http_client_from_env, load_env
from .pricing import Usage, cached_unknown, cost
from .repealed import is_repealed
from .retrieve.base import Retriever

WEB_DIR = Path(__file__).parent / "web"
MAX_QUESTION_CHARS = 500
# 请求体上限：500 个汉字即使全部写成 \uXXXX 转义也只有约 3KB，超过就不往内存里读了。
MAX_BODY_BYTES = 8 * 1024
# 正在处理加排队的问答上限；再多就直接请对方稍后再试，不让等待的请求占满工作线程。
MAX_PENDING = 5


@dataclass(frozen=True)
class Prices:
    """每百万 token 的美元单价，字段名和评测命令的价格参数一致，直接交给 pricing.cost。"""

    price_in: float
    price_out: float
    price_cached: float


@dataclass(frozen=True)
class Stage:
    client: ChatClient
    effort: str | None = None
    prices: Prices | None = None


_UNKNOWN: Usage = (None, None, None, None)


def _billable(completions: Sequence[Completion], failed: bool, failed_usage: Usage | None) -> list[Usage]:
    """这次请求发给服务商的各轮用量。失败的那一轮也发出去了，接口没报用量时记为未知，
    整段花费随之未知（和 agent_eval 的口径一致）。"""
    usages: list[Usage] = [
        (c.prompt_tokens, c.completion_tokens, c.cached_prompt_tokens, c.reasoning_tokens) for c in completions
    ]
    if failed:
        usages.append(failed_usage or _UNKNOWN)
    return usages


def _status(checked: Checked) -> str:
    if checked.answered:
        return "conditional" if checked.conditional else "answered"
    # 缺核心法条是模型自己说依据不够；其余（格式错、引用核对不过、调用失败等）是没能给出合格回答。
    return "refused" if checked.reason == "model_refused" else "failed"


def _total(values: list[int | None]) -> int | None:
    return None if None in values else sum(v for v in values if v is not None)


def _spend(usages: list[Usage], prices: Prices | None) -> dict[str, Any]:
    """一段的用量和估算花费；任何一轮用量未知或没配单价则花费未知。"""
    return {
        "prompt_tokens": _total([u[0] for u in usages]),
        "completion_tokens": _total([u[1] for u in usages]),
        "cost_usd": None if prices is None else cost(usages, prices),
        "cost_upper_bound": cached_unknown(usages),
    }


class Pipeline:
    def __init__(
        self,
        articles: Sequence[Article],
        retriever: Retriever,
        fixed: Stage,
        agent: Stage | None = None,
        agent_tools: AgentTools | None = None,
        *,
        top: int = 5,
        depth: int = 50,
        log_path: Path | None = None,
    ) -> None:
        if (agent is None) != (agent_tools is None):
            raise ValueError("agent 和 agent_tools 要么都给，要么都不给")
        self.articles = {a.id: a for a in articles}
        self.retriever = retriever
        self.fixed = fixed
        self.agent = agent
        self.agent_tools = agent_tools
        self.top = top
        self.depth = depth
        self.log_path = log_path
        if log_path is not None:
            # 启动时就确认日志能写，路径不对直接报错，而不是等第一道题花完钱才发现。
            _open_log(log_path).close()

    def _candidates(self, question: str) -> list[Article]:
        (hits,) = self.retriever.search_batch([question], self.depth)
        # 已废止的司法解释不交给模型，和评测口径一致。
        current = [self.articles[h.article_id] for h in hits if not is_repealed(self.articles[h.article_id])]
        return current[: self.top]

    def _run_fixed(self, question: str, candidates: list[Article]) -> tuple[Checked, list[Usage]]:
        try:
            checked, completion = fixed_answer(
                self.fixed.client, question, candidates, reasoning_effort=self.fixed.effort
            )
        except (httpx.HTTPError, BadResponse) as exc:
            usage = exc.usage if isinstance(exc, BadResponse) else None
            return Checked(False, "call_error", "", (), 0, ()), _billable([], True, usage)
        return checked, _billable([completion], False, None)

    def ask(self, question: str) -> dict[str, Any]:
        started = perf_counter()
        candidates = self._candidates(question)
        timings: dict[str, float | None] = {"retrieve": perf_counter() - started, "fixed": None, "agent": None}

        start = perf_counter()
        checked, fixed_usages = self._run_fixed(question, candidates)
        timings["fixed"] = perf_counter() - start
        route = "fixed"
        refs = {n: a for n, a in enumerate(candidates, 1)}
        stages = {"fixed": _spend(fixed_usages, self.fixed.prices) | {"status": _status(checked)}}

        if not checked.answered and self.agent is not None and self.agent_tools is not None:
            start = perf_counter()
            result = agent_answer(self.agent.client, question, self.agent_tools, reasoning_effort=self.agent.effort)
            timings["agent"] = perf_counter() - start
            agent_usages = _billable(result.completions, result.failed_seconds is not None, result.failed_usage)
            checked, route = result.checked, "agent"
            refs = {ref: self.articles[i] for ref, i in result.article_ids_by_ref.items()}
            stages["agent"] = _spend(agent_usages, self.agent.prices) | {"status": _status(checked)}
        timings["total"] = perf_counter() - started

        costs = [s["cost_usd"] for s in stages.values()]
        reply = {
            "id": uuid.uuid4().hex,
            "question": question,
            "status": _status(checked),
            "reason": checked.reason,
            "route": route,
            # 没作答时模型写的正文没经过核对，不给用户看；拒答只给缺哪些法条。
            "answer": checked.answer if checked.answered else "",
            "missing_facts": list(checked.missing_facts),
            "missing_law": list(checked.missing_law),
            # 只把核对通过的摘录给用户看；同一条法条的多段摘录分开列出。
            "citations": [
                {
                    "ref": ref,
                    "article_id": refs[ref].id,
                    "law": refs[ref].name,
                    "quote": quote,
                    "content": refs[ref].content,
                }
                for ref, quote, ok in checked.citations
                if ok and ref in refs
            ],
            "candidates": [{"article_id": a.id, "law": a.name} for a in candidates],
            "timings": timings,
            "stages": stages,
            "cost_usd": None if None in costs else sum(c for c in costs if c is not None),
            "answer_rule": ANSWER_RULE,
        }
        try:
            self._log(reply)
        except OSError as exc:
            # 回答已经生成、钱已经花了，记录写不进去只报告，不让这道题白答。
            print(f"请求记录写入失败：{exc}", file=sys.stderr)
        return reply

    def _log(self, reply: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        keep = ("id", "question", "status", "reason", "route", "timings", "stages", "cost_usd", "answer_rule")
        row = {"time": datetime.now(UTC).isoformat(timespec="seconds")} | {k: reply[k] for k in keep}
        with _open_log(self.log_path) as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _open_log(path: Path) -> Any:
    """以追加方式打开请求记录。提问原文可能含个人信息，目录和文件只给服务账户自己读写。"""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    os.chmod(path, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


class AskRequest(BaseModel):
    # 先去掉首尾空白再校验长度，空白不占 500 字的额度。
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)]


def create_app(pipeline: Pipeline, summary_path: Path, max_pending: int = MAX_PENDING) -> FastAPI:
    app = FastAPI(title="法条问答")
    # 只认本机地址：外部网页把自己的域名解析到 127.0.0.1 再来调接口时，Host 对不上，直接拒绝。
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    # 检索和重排模型在同一张显卡上，一次只处理一个问题。排队在事件循环里等，轮到了才占一个工作线程，
    # 所以问答再多，首页和评测结果也照常响应。
    turn = asyncio.Lock()
    pending = 0

    @app.post("/api/ask")
    async def ask(request: Request) -> dict[str, Any]:
        nonlocal pending
        # 只收 JSON：别的网站的网页跨站发 JSON 要先经过浏览器预检，这里不放行，
        # 它就没法用表单或纯文本请求绕过来花服务主人的额度。
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise HTTPException(status_code=415, detail="请求体要用 JSON")
        # 边收边数字节，超长就不往内存里读了；收完、校验通过才算进问答队列，
        # 卡在上传一半的连接占不住排队名额。
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                raise HTTPException(status_code=413, detail="请求太大")
        try:
            question = AskRequest.model_validate_json(bytes(body)).question
        except ValidationError:
            raise HTTPException(status_code=422, detail="问题不能为空，也不能超过 500 字") from None
        if pending >= max_pending:
            raise HTTPException(status_code=503, detail="排队的问题太多，请稍后再试")
        pending += 1
        try:
            async with turn:
                return await run_in_threadpool(pipeline.ask, question)
        finally:
            pending -= 1

    @app.get("/api/results")
    def results() -> Any:
        if not summary_path.is_file():
            raise HTTPException(status_code=404, detail="还没有生成评测汇总")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    @app.get("/")
    def ask_page() -> FileResponse:
        return FileResponse(WEB_DIR / "ask.html")

    @app.get("/results")
    def results_page() -> FileResponse:
        return FileResponse(WEB_DIR / "results.html")

    return app


def _prices(values: list[float] | None) -> Prices | None:
    return Prices(*values) if values else None


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动法条问答接口和评测结果页")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="0.6b", help="向量模型大小，0.6b 或 4b")
    parser.add_argument("--reranker", default="4b", help="重排模型大小，0.6b 或 4b")
    parser.add_argument("--gpu-memory", type=float, help="显卡上最多放多少 GB 模型，其余放内存")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--log", type=Path, default=Path("logs/requests.jsonl"))
    price_help = "输入、输出、缓存输入每百万 token 的美元单价"
    parser.add_argument("--fixed-price", type=float, nargs=3, metavar=("IN", "OUT", "CACHED"), help=price_help)
    parser.add_argument("--agent-price", type=float, nargs=3, metavar=("IN", "OUT", "CACHED"), help=price_help)
    args = parser.parse_args(argv)
    for name in ("fixed_price", "agent_price"):
        values = getattr(args, name)
        if values and not all(math.isfinite(v) and v >= 0 for v in values):
            parser.error(f"--{name.replace('_', '-')} 必须是有限的非负数")
    return args


def main(argv: list[str] | None = None) -> None:
    from .llm import HttpChatClient
    from .retrieve.bm25 import BM25Retriever
    from .retrieve.dense import DenseRetriever, LocalQwenEmbedder
    from .retrieve.rerank import LocalQwenReranker, RerankRetriever

    args = _parse_args(argv)
    load_env()
    articles = load_corpus(args.data_dir / "corpus.jsonl")
    cache = Path("data/cache")
    bm25 = BM25Retriever(articles, cache)
    embedder = LocalQwenEmbedder(args.model, "legal", args.gpu_memory)
    dense = DenseRetriever(articles, embedder, cache)
    scorer = LocalQwenReranker(args.reranker, "legal", args.gpu_memory)
    retriever = RerankRetriever([bm25, dense], scorer, articles, cache)
    # 在线问答不把模型回复存进磁盘缓存：提问和回复里可能有姓名、案情等个人信息。
    fixed = Stage(http_client_from_env(), os.environ.get("LLM_EFFORT") or None, _prices(args.fixed_price))
    agent, tools = None, None
    if all(os.environ.get(k) for k in ("AGENT_BASE_URL", "AGENT_API_KEY", "AGENT_MODEL")):
        client = HttpChatClient(os.environ["AGENT_BASE_URL"], os.environ["AGENT_API_KEY"], os.environ["AGENT_MODEL"])
        agent = Stage(client, os.environ.get("AGENT_EFFORT") or None, _prices(args.agent_price))
        tools = AgentTools(bm25, articles)
    pipeline = Pipeline(articles, retriever, fixed, agent, tools, log_path=args.log)
    # 先查一次，把向量和重排模型装进显卡：不预热的话第一位提问的人要多等四五分钟装模型（5070 实测）。
    print("正在加载检索模型……", flush=True)
    retriever.search_batch(["劳动合同解除"], 1)

    import uvicorn

    # 只监听本机：接口用的是服务主人的模型额度，别的电脑要用就走 SSH 端口转发。
    uvicorn.run(create_app(pipeline, args.summary), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
