import argparse
import json
import math
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

from .data import SPLIT_SEED, Article, Query, corpus_hash, load_corpus, load_queries, load_splits
from .metrics import mrr_at_k, recall_at_k
from .retrieve.base import Hit, Retriever
from .retrieve.bm25 import BM25Retriever
from .retrieve.dense import INSTRUCTIONS, MODELS, DenseRetriever, LocalQwenEmbedder
from .retrieve.hybrid import HybridRetriever
from .retrieve.rerank import INSTRUCTIONS as RERANK_INSTRUCTIONS
from .retrieve.rerank import MODELS as RERANK_MODELS
from .retrieve.rerank import LocalQwenReranker, RerankRetriever

OFFICIAL_TEST_SIZE = 308
OFFICIAL_CORPUS_SIZE = 55348


def _build_retriever(
    args: argparse.Namespace, articles: list[Article], cache: Path
) -> tuple[Retriever, dict[str, str]]:
    if args.retriever == "bm25":
        return BM25Retriever(articles, cache), {}
    embedder = LocalQwenEmbedder(args.model, args.instruction, args.gpu_memory)
    dense = DenseRetriever(articles, embedder, cache)
    info = {"model": embedder.model_id, "instruction": args.instruction, "precision": embedder.precision}
    if args.retriever == "dense":
        return dense, info
    first_stage: list[Retriever] = [BM25Retriever(articles, cache), dense]
    if args.retriever == "hybrid":
        return HybridRetriever(first_stage, weights=[args.bm25_weight, 1.0]), info
    scorer = LocalQwenReranker(args.reranker, args.rerank_instruction, args.gpu_memory)
    info.update(reranker=scorer.model_id, rerank_instruction=args.rerank_instruction, rerank_precision=scorer.precision)
    return RerankRetriever(first_stage, scorer, articles, cache, after_first_stage=embedder.release), info


def _score(queries: list[Query], rankings: list[list[Hit]]) -> tuple[dict[str, float], list[dict[str, object]]]:
    records: list[dict[str, object]] = []
    per_query: list[dict[str, float]] = []
    for query, hits in zip(queries, rankings, strict=True):
        ids = [hit.article_id for hit in hits]
        metrics = {
            "recall@10": recall_at_k(ids, query.gold_ids, 10),
            "recall@50": recall_at_k(ids, query.gold_ids, 50),
            "mrr@10": mrr_at_k(ids, query.gold_ids, 10),
        }
        per_query.append(metrics)
        records.append(
            {
                "query_id": query.id,
                "question": query.text,
                "gold_ids": query.gold_ids,
                "hits": [asdict(hit) for hit in hits],
                **metrics,
            }
        )
    means = {key: fmean(row[key] for row in per_query) for key in per_query[0]}
    return means, records


def _parse_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    parser.add_argument("--retriever", required=True, choices=("bm25", "dense", "hybrid", "rerank"))
    parser.add_argument("--split", required=True, choices=("tune", "test", "train"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", choices=tuple(MODELS), help="向量模型大小，默认 0.6b")
    parser.add_argument("--instruction", choices=tuple(INSTRUCTIONS), help="问题前的任务说明，默认 legal")
    parser.add_argument("--gpu-memory", type=float, help="显卡上最多放多少 GB 模型，其余放内存；显存装不下时用")
    parser.add_argument("--bm25-weight", type=float, help="hybrid 的 BM25 权重，默认 1.0；向量权重固定为 1")
    parser.add_argument("--reranker", choices=tuple(RERANK_MODELS), help="重排模型大小，默认 0.6b")
    parser.add_argument("--rerank-instruction", choices=tuple(RERANK_INSTRUCTIONS), help="重排任务说明，默认 legal")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)
    if args.retriever == "bm25" and (args.model or args.instruction or args.gpu_memory is not None):
        parser.error("--model、--instruction 和 --gpu-memory 只对 dense、hybrid、rerank 生效")
    if args.bm25_weight is not None and args.retriever != "hybrid":
        parser.error("--bm25-weight 只对 hybrid 生效")
    if (args.reranker or args.rerank_instruction) and args.retriever != "rerank":
        parser.error("--reranker 和 --rerank-instruction 只对 rerank 生效")
    for option, value in [("--gpu-memory", args.gpu_memory), ("--bm25-weight", args.bm25_weight)]:
        if value is not None and not (math.isfinite(value) and value > 0):
            parser.error(f"{option} 必须是大于 0 的数，且必须有限")
    if args.retriever == "hybrid" and args.bm25_weight is None:
        args.bm25_weight = 1.0
    args.reranker = args.reranker or "0.6b"
    args.rerank_instruction = args.rerank_instruction or "legal"
    args.model = args.model or "0.6b"
    args.instruction = args.instruction or "legal"
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0")
    return args


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="STARD 法条检索评测")
    args = _parse_args(parser, argv)
    start = perf_counter()
    raw = args.data_dir
    splits = load_splits(load_queries(raw / "queries.json"), raw / "stard_dev.query.txt", raw / "stard_qrels.dev.tsv")
    if len(splits["test"]) != OFFICIAL_TEST_SIZE:
        raise SystemExit(f"官方验证集应为 {OFFICIAL_TEST_SIZE} 题，实际 {len(splits['test'])} 题，数据可能不完整")
    queries = splits[args.split][: args.limit]
    if not queries:
        parser.error(f"{args.split} 集没有题目")
    articles = load_corpus(raw / "corpus.jsonl")
    if len(articles) != OFFICIAL_CORPUS_SIZE:
        raise SystemExit(f"法条库应为 {OFFICIAL_CORPUS_SIZE} 条，实际 {len(articles)} 条，数据可能不完整")
    known = {a.id for a in articles}
    missing = sorted({g for s in splits.values() for q in s for g in q.gold_ids} - known)
    if missing:
        raise SystemExit(f"法条库缺少 {len(missing)} 条标准答案法条（例如 {missing[0]}），数据可能不完整")
    retriever, info = _build_retriever(args, articles, Path("data/cache"))
    rankings = retriever.search_batch([q.text for q in queries], k=50)
    metrics, records = _score(queries, rankings)
    counts = retriever.candidate_counts if isinstance(retriever, RerankRetriever) else []
    elapsed = perf_counter() - start
    config = {
        "retriever": retriever.name,
        "model": info.get("model"),
        "instruction": info.get("instruction"),
        "precision": info.get("precision"),
        "bm25_weight": args.bm25_weight,
        "reranker": info.get("reranker"),
        "rerank_instruction": info.get("rerank_instruction"),
        "rerank_precision": info.get("rerank_precision"),
        "rerank_depth": retriever.depth if isinstance(retriever, RerankRetriever) else None,
        "mean_candidates": fmean(counts) if counts else None,
        "max_candidates": max(counts) if counts else None,
        "split": args.split,
        "num_queries": len(queries),
        "seed": SPLIT_SEED,
        "corpus_size": len(articles),
        "corpus_sha256": corpus_hash(articles),
    }
    result = {"config": config, "metrics": metrics, "elapsed_seconds": elapsed, "queries": records}
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path("runs") / f"{stamp}-{retriever.name}-{args.split}.json"
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    print(
        f"{retriever.name} {args.split} 题数={len(queries)} Recall@10={metrics['recall@10']:.2%} "
        f"Recall@50={metrics['recall@50']:.2%} MRR@10={metrics['mrr@10']:.4f} 总耗时={elapsed:.2f}s {path}"
    )


if __name__ == "__main__":
    main()
