import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlparse

from .agent import AgentTools, answer_question
from .answer import ANSWER_RULE
from .answer_eval import _answer_metrics, _AnswerRecord, _mean_known, _ratio
from .data import corpus_hash, load_corpus
from .llm import CachedChatClient, ChatClient, HttpChatClient, load_env
from .pricing import Usage, add_price_args, cached_unknown, check_price_args, cost, p95
from .retrieve.bm25 import BM25Retriever


@dataclass
class _Record(_AnswerRecord):
    search_queries: list[str]
    read_ids: list[int]
    tool_calls: int
    turns: int
    cached_prompt_tokens: int | None
    reasoning_tokens: int | None
    cost: float | None
    cost_upper_bound: bool


def _client_from_env() -> CachedChatClient:
    keys = ("AGENT_BASE_URL", "AGENT_API_KEY", "AGENT_MODEL")
    missing = [key for key in keys if not os.environ.get(key)]
    if missing:
        raise SystemExit("请设置环境变量 " + "、".join(missing))
    client = HttpChatClient(os.environ["AGENT_BASE_URL"], os.environ["AGENT_API_KEY"], os.environ["AGENT_MODEL"])
    return CachedChatClient(client, Path("data/cache"))


def _total_tokens(values: list[int | None], *, require_all: bool = False) -> int | None:
    known = [n for n in values if n is not None]
    return sum(known) if known and (not require_all or len(known) == len(values)) else None


def _evaluate_query(
    query: dict[str, Any], *, tools: AgentTools, client: ChatClient, effort: str | None, args: argparse.Namespace
) -> _Record:
    gold_ids: list[int] = query["gold_ids"]
    result = answer_question(
        client,
        query["question"],
        tools,
        excluded_ids=frozenset(gold_ids) if args.mode == "no-gold" else frozenset(),
        reasoning_effort=effort,
        max_turns=args.max_turns,
    )
    checked = result.checked
    ids = result.article_ids_by_ref
    rounds = result.completions
    failed = result.failed_seconds is not None
    usages: list[Usage] = [
        (c.prompt_tokens, c.completion_tokens, c.cached_prompt_tokens, c.reasoning_tokens) for c in rounds
    ]
    if failed:
        # 失败轮上游也可能计费：有报告的用量就算进去，没有就让整题用量和花费记为未知。
        usages.append(result.failed_usage or (None, None, None, None))
    # 各类用量只有每一轮都报告了才算整题总数，否则记为未知，不拿部分轮次冒充整题。
    prompt = _total_tokens([u[0] for u in usages], require_all=True)
    completion = _total_tokens([u[1] for u in usages], require_all=True)
    cached = _total_tokens([u[2] for u in usages], require_all=True)
    return _Record(
        query_id=query["query_id"],
        question=query["question"],
        mode=args.mode,
        gold_ids=gold_ids,
        answered=checked.answered,
        conditional=checked.conditional,
        reason=checked.reason,
        answer=checked.answer,
        valid_article_ids=[ids[ref] for ref in checked.valid_refs],
        answer_article_ids=list(dict.fromkeys(ids[ref] for ref in checked.answer_refs if ref in ids)),
        invalid_citations=checked.invalid_citations,
        bad_refs=checked.bad_refs,
        missing_facts=checked.missing_facts,
        missing_law=checked.missing_law,
        citations=[
            {"ref": ref, "article_id": article_id, "quote": quote, "valid": ok}
            for article_id, (ref, quote, ok) in zip(result.citation_article_ids, checked.citations, strict=True)
        ],
        prompt_tokens=prompt,
        completion_tokens=completion,
        seconds=sum(c.seconds for c in rounds) + (result.failed_seconds or 0.0),
        cached=bool(rounds) and not failed and all(c.cached for c in rounds),
        search_queries=result.search_queries,
        read_ids=result.read_ids,
        tool_calls=sum(len(c.tool_calls or ()) for c in rounds),
        turns=len(rounds) + failed,
        cached_prompt_tokens=cached,
        reasoning_tokens=_total_tokens([u[3] for u in usages], require_all=True),
        cost=cost(usages, args),
        cost_upper_bound=cached_unknown(usages),
    )


def _summarize(rows: list[_Record]) -> dict[str, object]:
    recall = [
        len(set(row.gold_ids).intersection(row.read_ids)) / len(set(row.gold_ids)) for row in rows if row.gold_ids
    ]
    costs = [row.cost for row in rows if row.cost is not None]
    seconds = [row.seconds for row in rows]
    return _answer_metrics(rows) | {
        "mean_read_gold_recall": _ratio(sum(recall), len(recall)),
        # 作答题里，正文引用的法条有没读过的（模型凭记忆给了编号和原文）。核对照样按库里原文做，单列便于解读。
        "answered_with_unread_citation": sum(
            row.answered and not set(row.answer_article_ids) <= set(row.read_ids) for row in rows
        ),
        "mean_tool_calls": _ratio(sum(row.tool_calls for row in rows), len(rows)),
        "mean_turns": _ratio(sum(row.turns for row in rows), len(rows)),
        "turn_limit_count": sum(row.reason == "turn_limit" for row in rows),
        "mean_prompt_tokens": _mean_known([row.prompt_tokens for row in rows]),
        "mean_completion_tokens": _mean_known([row.completion_tokens for row in rows]),
        "mean_cached_prompt_tokens": _mean_known([row.cached_prompt_tokens for row in rows]),
        "mean_reasoning_tokens": _mean_known([row.reasoning_tokens for row in rows]),
        "unknown_token_calls": sum(row.prompt_tokens is None or row.completion_tokens is None for row in rows),
        "mean_cost": _ratio(sum(costs), len(costs)),
        "p95_cost": p95(costs),
        "cost_upper_bound_queries": sum(row.cost is not None and row.cost_upper_bound for row in rows),
        "mean_seconds": _ratio(sum(seconds), len(seconds)),
        "p95_seconds": p95(seconds),
        "calls": sum(not row.cached for row in rows),
        "cache_hits": sum(row.cached for row in rows),
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STARD 模型自主查法条与带出处回答评测")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=("normal", "no-gold"), default="normal")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    add_price_args(parser)
    args = parser.parse_args(argv)
    if args.workers <= 0 or args.max_turns <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--workers、--max-turns 和 --limit 必须大于 0")
    check_price_args(parser, args)
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    source = json.loads(args.run.read_text(encoding="utf-8"))
    config = source["config"]
    articles = load_corpus(args.data_dir / "corpus.jsonl")
    if len(articles) != config["corpus_size"] or corpus_hash(articles) != config["corpus_sha256"]:
        raise SystemExit("法条库条数或 corpus_sha256 与来源检索结果不一致")
    load_env()
    client = _client_from_env()
    effort = os.environ.get("AGENT_EFFORT") or None
    tools = AgentTools(BM25Retriever(articles), articles)
    queries = sorted(source["queries"][: args.limit], key=lambda q: q["query_id"])
    evaluate = partial(_evaluate_query, tools=tools, client=client, effort=effort, args=args)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, queries))
    metrics = _summarize(rows)
    result = {
        "config": {
            "mode": args.mode,
            "model": client.model,
            "effort": effort,
            "answer_rule": ANSWER_RULE,
            "endpoint_host": urlparse(client.endpoint).hostname,
            "max_turns": args.max_turns,
            "price_in": args.price_in,
            "price_out": args.price_out,
            "price_cached": args.price_cached,
            "limit": args.limit,
            "workers": args.workers,
            "source_run": args.run.name,
            "source_config": config,
        },
        "metrics": metrics,
        "queries": [asdict(row) for row in rows],
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path("runs") / f"{stamp}-agent-{args.mode}-{args.run.stem}.json"
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    print(f"{args.mode} {json.dumps(metrics, ensure_ascii=False)} {path}")


if __name__ == "__main__":
    main()
