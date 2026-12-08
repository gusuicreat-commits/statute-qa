import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SPLIT_SEED = 20261208


@dataclass(frozen=True)
class Article:
    id: int
    name: str
    content: str


@dataclass(frozen=True)
class Query:
    id: int
    text: str
    gold_ids: tuple[int, ...]


def load_corpus(path: str | Path) -> list[Article]:
    with Path(path).open(encoding="utf-8") as source:
        return [
            Article(row["id"], row["name"], row["content"].replace("\\n", "\n").strip())
            for row in map(json.loads, source)
        ]


def corpus_hash(articles: list[Article]) -> str:
    digest = hashlib.sha256()
    for article in articles:
        row = json.dumps([article.id, article.name, article.content], ensure_ascii=False)
        digest.update((row + "\n").encode())
    return digest.hexdigest()


def load_queries(path: str | Path) -> list[Query]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Query(row["query_id"], row["问题"], tuple(row["match_id"])) for row in rows]


def load_splits(
    queries: list[Query],
    dev_query_path: str | Path,
    qrels_path: str | Path,
    tune_size: int = 200,
    seed: int = SPLIT_SEED,
) -> dict[str, list[Query]]:
    by_id: dict[int, Query] = {}
    for query in queries:
        if query.id in by_id:
            raise ValueError(f"queries.json 中题号 {query.id} 重复")
        by_id[query.id] = query

    gold: dict[int, set[int]] = defaultdict(set)
    with Path(qrels_path).open(encoding="utf-8") as source:
        for line in source:
            qid, article_id = map(int, line.split("\t"))
            gold[qid].add(article_id)

    test: list[Query] = []
    test_ids: set[int] = set()
    with Path(dev_query_path).open(encoding="utf-8") as source:
        for line in source:
            raw_id, text = line.rstrip("\r\n").split("\t", 1)
            qid = int(raw_id)
            if qid not in by_id or qid in test_ids:
                raise ValueError(f"验证集题号 {qid} 未收录或重复")
            query = by_id[qid]
            # 官方单行 TSV 省去了 JSON 题目内部的换行，例如第 863 题。
            if query.text.replace("\r", "").replace("\n", "") != text:
                raise ValueError(f"题号 {qid} 的问题文本不一致")
            if gold.pop(qid, None) != set(query.gold_ids):
                raise ValueError(f"题号 {qid} 的 qrels 与 match_id 不一致")
            test.append(query)
            test_ids.add(qid)
    if gold:
        raise ValueError(f"qrels 中的题号 {min(gold)} 不在验证集")

    train = [query for query in queries if query.id not in test_ids]
    tune = random.Random(seed).sample(train, min(tune_size, len(train)))
    return {"train": train, "tune": sorted(tune, key=lambda q: q.id), "test": test}
