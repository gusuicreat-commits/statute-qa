import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import httpx

from .answer import ANSWER_RULE, Checked, answer_question
from .data import Article, corpus_hash, load_corpus
from .llm import BadResponse, ChatClient, client_from_env, load_env
from .pricing import Usage, add_price_args, cached_unknown, check_price_args, cost, p95
from .repealed import is_repealed, law_name


@dataclass
class _AnswerRecord:
    query_id: int
    question: str
    mode: str
    gold_ids: list[int]
    answered: bool
    conditional: bool
    reason: str | None
    answer: str
    valid_article_ids: list[int]
    answer_article_ids: list[int]
    invalid_citations: int
    bad_refs: tuple[int, ...]
    missing_facts: tuple[str, ...]
    missing_law: tuple[str, ...]
    citations: list[dict[str, object]]
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float
    cached: bool


@dataclass
class _Record(_AnswerRecord):
    candidate_ids: list[int]
    cost: float | None
    cost_upper_bound: bool


def _unrelated_hits(queries: list[dict[str, Any]], top: int, corpus: dict[int, Article]) -> list[list[dict[str, Any]]]:
    """每题换成另一道题的前 top 条，且两边涉及的法律（标准答案和各自候选）互不相同。"""
    tops = [_current(q["hits"], corpus)[:top] for q in queries]
    laws = [
        {law_name(corpus[i]) for i in q["gold_ids"]} | {law_name(corpus[h["article_id"]]) for h in t}
        for q, t in zip(queries, tops, strict=True)
    ]
    picked = []
    for i in range(len(queries)):
        offsets = [(i + len(queries) // 2 + k) % len(queries) for k in range(len(queries))]
        j = next((j for j in offsets if j != i and laws[i].isdisjoint(laws[j])), None)
        if j is None:
            raise SystemExit(f"题 {queries[i]['query_id']} 找不到涉及法律完全不同的另一道题，题目太少")
        picked.append(tops[j])
    return picked


def _current(hits: list[dict[str, Any]], corpus: dict[int, Article]) -> list[dict[str, Any]]:
    # 已废止的司法解释不交给模型，避免回答引用失效条文；检索评测不受影响。
    return [h for h in hits if not is_repealed(corpus[h["article_id"]])]


def _candidates(
    queries: list[dict[str, Any]], mode: str, top: int, corpus: dict[int, Article]
) -> list[list[dict[str, Any]]]:
    if mode == "unrelated":
        return _unrelated_hits(queries, top, corpus)
    if mode == "no-gold":
        return [[h for h in _current(q["hits"], corpus) if h["article_id"] not in q["gold_ids"]][:top] for q in queries]
    return [_current(q["hits"], corpus)[:top] for q in queries]


def _evaluate_query(
    query: dict[str, Any],
    hits: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    corpus: dict[int, Article],
    client: ChatClient,
    effort: str | None = None,
) -> _Record:
    ids = [h["article_id"] for h in hits]
    completion = None
    failed_usage: Usage | None = None
    seconds = 0.0
    if args.min_score is not None and (not hits or hits[0]["score"] < args.min_score):
        checked = Checked(False, "low_score", "", (), 0, ())
    else:
        start = perf_counter()
        try:
            checked, completion = answer_question(
                client, query["question"], [corpus[i] for i in ids], reasoning_effort=effort
            )
            seconds = completion.seconds
        except (httpx.HTTPError, ValueError) as exc:
            # 中转站断连或返回内容残缺：这一题记为调用失败并拒答，不中断整次评测；耗时照实记录。
            # 回复不可用但接口报了用量（例如被截断）时上游照样计费，用量和花费照算；否则记为未知。
            checked = Checked(False, "call_error", "", (), 0, ())
            seconds = perf_counter() - start
            failed_usage = exc.usage if isinstance(exc, BadResponse) else None
    usage: Usage | None = (
        (completion.prompt_tokens, completion.completion_tokens, completion.cached_prompt_tokens, None)
        if completion
        else failed_usage
    )
    return _Record(
        query_id=query["query_id"],
        question=query["question"],
        mode=args.mode,
        candidate_ids=ids,
        gold_ids=query["gold_ids"],
        answered=checked.answered,
        conditional=checked.conditional,
        reason=checked.reason,
        answer=checked.answer,
        valid_article_ids=[ids[n - 1] for n in checked.valid_refs],
        answer_article_ids=[ids[n - 1] for n in checked.answer_refs if 1 <= n <= len(ids)],
        invalid_citations=checked.invalid_citations,
        bad_refs=checked.bad_refs,
        missing_facts=checked.missing_facts,
        missing_law=checked.missing_law,
        citations=[
            {"ref": ref, "article_id": ids[ref - 1] if 1 <= ref <= len(ids) else None, "quote": quote, "valid": ok}
            for ref, quote, ok in checked.citations
        ],
        prompt_tokens=usage[0] if usage else None,
        completion_tokens=usage[1] if usage else None,
        seconds=seconds,
        cached=completion.cached if completion else False,
        cost=cost([usage] if usage else [], args),
        cost_upper_bound=bool(usage) and cached_unknown([usage] if usage else []),
    )


def _ratio(total: float, count: int) -> float | None:
    return total / count if count else None


def _mean_known(values: list[int | None]) -> float | None:
    known = [n for n in values if n is not None]
    return _ratio(sum(known), len(known))


def _answer_metrics(rows: Sequence[_AnswerRecord]) -> dict[str, object]:
    answered = [r for r in rows if r.answered]
    valid = sum(len(r.valid_article_ids) for r in rows)
    # 标准答案命中只看正文实际标注的法条；作答题里正文标的编号都已核对通过。
    gold_counts = [sum(i in r.gold_ids for i in r.answer_article_ids) for r in answered]
    called = [r for r in rows if r.reason != "low_score"]
    replied = [r for r in called if r.reason not in ("call_error", "turn_limit")]
    return {
        "num_queries": len(rows),
        "answer_rate": _ratio(len(answered), len(rows)),
        # 作答里分情况回答（结论取决于题中没交代的事实）的题占全部题的比例，已含在 answer_rate 里。
        "conditional_answer_rate": _ratio(sum(r.conditional for r in answered), len(rows)),
        # 调用失败也算拒答；单列失败率，并只在拿到回复的题里算模型自己拒答的比例，避免把接口故障当成会拒答。
        "call_error_rate": _ratio(sum(r.reason == "call_error" for r in rows), len(rows)),
        "model_refusal_rate_among_replies": _ratio(sum(r.reason == "model_refused" for r in replied), len(replied)),
        "refusal_reasons": Counter(r.reason for r in rows if r.reason is not None),
        "valid_citation_rate": _ratio(valid, valid + sum(r.invalid_citations for r in rows)),
        "answered_gold_hit_rate": _ratio(sum(n > 0 for n in gold_counts), len(answered)),
        "answered_gold_citation_rate": _ratio(sum(gold_counts), sum(len(r.answer_article_ids) for r in answered)),
    }


def _summarize(rows: list[_Record], mode: str) -> dict[str, object]:
    called = [r for r in rows if r.reason != "low_score"]
    fresh = [r for r in called if not r.cached]
    costs = [r.cost for r in called if r.cost is not None]
    seconds = [r.seconds for r in called]
    metrics = _answer_metrics(rows) | {
        # token 只对拿到回复、且接口报了用量的调用求平均；未知的单独计数。
        "mean_prompt_tokens": _mean_known([r.prompt_tokens for r in called]),
        "mean_completion_tokens": _mean_known([r.completion_tokens for r in called]),
        "unknown_token_calls": sum(r.prompt_tokens is None or r.completion_tokens is None for r in called),
        # 耗时按每题记录的实际请求耗时算，命中缓存的题沿用首次请求的耗时，和对照组同一口径。
        "mean_seconds": _ratio(sum(seconds), len(seconds)),
        "p95_seconds": p95(seconds),
        "mean_cost": _ratio(sum(costs), len(costs)),
        "p95_cost": p95(costs),
        "cost_upper_bound_queries": sum(r.cost is not None and r.cost_upper_bound for r in called),
        "calls": len(fresh),
        "cache_hits": sum(r.cached for r in rows),
    }
    if mode == "normal":
        with_gold = [r for r in rows if not set(r.gold_ids).isdisjoint(r.candidate_ids)]
        metrics["answer_rate_with_gold_candidate"] = _ratio(sum(r.answered for r in with_gold), len(with_gold))
    return metrics


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STARD 带出处回答与拒答评测")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--mode", choices=("normal", "no-gold", "unrelated"), default="normal")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    add_price_args(parser)
    args = parser.parse_args(argv)
    check_price_args(parser, args)
    if args.top <= 0 or args.workers <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--top、--workers 和 --limit 必须大于 0")
    if args.min_score is not None and not math.isfinite(args.min_score):
        parser.error("--min-score 必须是有限数")
    if args.min_score is not None and args.mode == "unrelated":
        parser.error("unrelated 模式的候选来自别的题，检索分数和本题无关，不能用 --min-score")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    source = json.loads(args.run.read_text(encoding="utf-8"))
    config = source["config"]
    articles = load_corpus(args.data_dir / "corpus.jsonl")
    if len(articles) != config["corpus_size"] or corpus_hash(articles) != config["corpus_sha256"]:
        raise SystemExit("法条库条数或 corpus_sha256 与来源检索结果不一致")
    load_env()
    client = client_from_env()
    # 可选的推理强度，给推理模型用；留空时用温度 0，和以前的请求、缓存完全一样。
    effort = os.environ.get("LLM_EFFORT") or None
    corpus = {a.id: a for a in articles}
    evaluate = partial(_evaluate_query, args=args, corpus=corpus, client=client, effort=effort)
    queries = sorted(source["queries"][: args.limit], key=lambda q: q["query_id"])
    candidates = _candidates(queries, args.mode, args.top, corpus)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, queries, candidates))
    metrics = _summarize(rows, args.mode)
    result = {
        "config": {
            "model": client.model,
            "effort": effort,
            "answer_rule": ANSWER_RULE,
            "endpoint_host": urlparse(client.endpoint).hostname,
            "top": args.top,
            "mode": args.mode,
            "min_score": args.min_score,
            "limit": args.limit,
            "workers": args.workers,
            "price_in": args.price_in,
            "price_out": args.price_out,
            "price_cached": args.price_cached,
            "source_run": args.run.name,
            "source_config": config,
        },
        "metrics": metrics,
        "queries": [asdict(r) for r in rows],
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path("runs") / f"{stamp}-answer-{args.mode}-{args.run.stem}.json"
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    print(f"{args.mode} {json.dumps(metrics, ensure_ascii=False)} {path}")


if __name__ == "__main__":
    main()
