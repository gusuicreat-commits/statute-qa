"""问答接口和评测结果页：便宜模型按前 5 条候选先答，答不了的交给强模型自己查（和评测里的分级一致）。"""

import argparse
import json
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import AgentTools
from .agent import answer_question as agent_answer
from .answer import ANSWER_RULE, Checked
from .answer import answer_question as fixed_answer
from .data import Article, load_corpus
from .llm import BadResponse, ChatClient, Completion, client_from_env, load_env
from .pricing import Usage, cached_unknown, cost
from .repealed import is_repealed
from .retrieve.base import Retriever

WEB_DIR = Path(__file__).parent / "web"
MAX_QUESTION_CHARS = 500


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


def _usage(completion: Completion) -> Usage:
    return (
        completion.prompt_tokens,
        completion.completion_tokens,
        completion.cached_prompt_tokens,
        completion.reasoning_tokens,
    )


def _status(checked: Checked) -> str:
    if checked.answered:
        return "conditional" if checked.conditional else "answered"
    # 缺核心法条是模型自己说依据不够；其余（格式错、引用核对不过、调用失败等）是没能给出合格回答。
    return "refused" if checked.reason == "model_refused" else "failed"


def _total(values: list[int | None]) -> int | None:
    return sum(v for v in values if v is not None) if values and None not in values else None


def _spend(usages: list[Usage], prices: Prices | None) -> dict[str, Any]:
    """一段的用量和估算花费；任何一轮用量未知则合计未知，没配单价则花费未知。"""
    return {
        "prompt_tokens": _total([u[0] for u in usages]),
        "completion_tokens": _total([u[1] for u in usages]),
        "cost_usd": cost(usages, prices) if prices else None,
        "cost_upper_bound": bool(usages) and cached_unknown(usages),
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
            return Checked(False, "call_error", "", (), 0, ()), [usage] if usage else []
        return checked, [_usage(completion)]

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
            agent_usages = [_usage(c) for c in result.completions]
            if result.failed_usage is not None:
                agent_usages.append(result.failed_usage)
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
            "answer": checked.answer,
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
        self._log(reply)
        return reply

    def _log(self, reply: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        keep = ("id", "question", "status", "reason", "route", "timings", "stages", "cost_usd", "answer_rule")
        row = {"time": datetime.now(UTC).isoformat(timespec="seconds")} | {k: reply[k] for k in keep}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def create_app(pipeline: Pipeline, summary_path: Path) -> FastAPI:
    app = FastAPI(title="法条问答")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    # 本地模型一次只处理一个问题：问答接口用 async 直接调用，请求按到达顺序逐个处理。
    @app.post("/api/ask")
    async def ask(request: AskRequest) -> dict[str, Any]:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="问题不能为空")
        return pipeline.ask(question)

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
    parser.add_argument("--host", default="127.0.0.1")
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
        if values and not all(v >= 0 for v in values):
            parser.error(f"--{name.replace('_', '-')} 必须是非负数")
    return args


def main(argv: list[str] | None = None) -> None:
    from .llm import CachedChatClient, HttpChatClient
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
    fixed = Stage(client_from_env(), os.environ.get("LLM_EFFORT") or None, _prices(args.fixed_price))
    agent, tools = None, None
    if all(os.environ.get(k) for k in ("AGENT_BASE_URL", "AGENT_API_KEY", "AGENT_MODEL")):
        client = HttpChatClient(os.environ["AGENT_BASE_URL"], os.environ["AGENT_API_KEY"], os.environ["AGENT_MODEL"])
        agent = Stage(
            CachedChatClient(client, cache), os.environ.get("AGENT_EFFORT") or None, _prices(args.agent_price)
        )
        tools = AgentTools(bm25, articles)
    pipeline = Pipeline(articles, retriever, fixed, agent, tools, log_path=args.log)

    import uvicorn

    uvicorn.run(create_app(pipeline, args.summary), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
