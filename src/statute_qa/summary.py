"""把 results/manifest.json 列出的评测报告汇总成 results/summary.json，供评测结果页展示。

runs/ 不入库，汇总里记下每份报告的文件名和 sha256，看得出数字来自哪次运行。"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

METRICS = {
    "retrieval": ("recall@10", "recall@50", "mrr@10"),
    "answer": (
        "answer_rate",
        "conditional_answer_rate",
        "valid_citation_rate",
        "answered_gold_hit_rate",
        "handoff_rate",
        "mean_cost",
        "cost_upper_bound_queries",
        "mean_seconds",
        "p95_seconds",
    ),
}


def _load(root: Path, name: str) -> tuple[dict[str, Any], dict[str, str]]:
    path = root / name
    raw = path.read_bytes()
    return json.loads(raw), {"file": name, "sha256": hashlib.sha256(raw).hexdigest()}


def _answer_rule(report: dict[str, Any], name: str) -> str:
    config = report["config"]
    # 分级报告的规则版本记在两段各自的配置里，合并时已校验一致。
    rule = config.get("answer_rule") or config.get("fixed_config", {}).get("answer_rule")
    if not isinstance(rule, str) or not rule:
        raise SystemExit(f"{name} 没有记录回答规则版本，是旧规则下的报告，不能放进汇总")
    return rule


def _row(root: Path, kind: str, spec: dict[str, Any]) -> dict[str, Any]:
    report, source = _load(root, spec["run"])
    metrics = report["metrics"]
    row: dict[str, Any] = {
        "label": spec["label"],
        "used": spec.get("used", False),
        "metrics": {k: metrics.get(k) for k in METRICS[kind]},
        "sources": [source],
    }
    if kind == "answer":
        answered = [q for q in report["queries"] if q["answered"]]
        row["gold_answered"] = sum(bool(set(q["answer_article_ids"]) & set(q["gold_ids"])) for q in answered)
        row["num_queries"] = metrics["num_queries"]
        row["answer_rule"] = _answer_rule(report, spec["run"])
        if "no_gold_run" in spec:
            no_gold, no_gold_source = _load(root, spec["no_gold_run"])
            if _answer_rule(no_gold, spec["no_gold_run"]) != row["answer_rule"]:
                raise SystemExit(f"{spec['label']}：正常提问和去掉标准答案的两份报告回答规则版本不同")
            if report["config"].get("mode") != "normal" or no_gold["config"].get("mode") != "no-gold":
                raise SystemExit(f"{spec['label']}：run 要放正常提问的报告，no_gold_run 要放去掉标准答案的报告")
            if [q["query_id"] for q in report["queries"]] != [q["query_id"] for q in no_gold["queries"]]:
                raise SystemExit(f"{spec['label']}：两份报告的题目不一样")
            row["no_gold_answer_rate"] = no_gold["metrics"]["answer_rate"]
            row["sources"].append(no_gold_source)
    return row


def build(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    sections = []
    for section in manifest["sections"]:
        kind = section["kind"]
        if kind not in METRICS:
            raise SystemExit(f"不认识的汇总类型 {kind}")
        rows = [_row(root, kind, spec) for spec in section["rows"]]
        if kind == "answer" and len({r["answer_rule"] for r in rows}) != 1:
            # 同一张表里的作答率必须是同一套回答规则算出来的。
            raise SystemExit(f"「{section['title']}」里的报告回答规则版本不一致")
        sections.append({k: v for k, v in section.items() if k != "rows"} | {"rows": rows})
    return {"sections": sections}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="汇总评测报告，供评测结果页展示")
    parser.add_argument("--manifest", type=Path, default=Path("results/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--root", type=Path, default=Path("."), help="报告路径相对的目录，默认仓库根目录")
    args = parser.parse_args(argv)
    summary = build(json.loads(args.manifest.read_text(encoding="utf-8")), args.root)
    # 每次运行写自己独占的临时文件，写完再整体替换：服务运行中刷新汇总、甚至两次刷新同时跑，
    # 结果页都不会读到写了一半的文件。
    fd, name = tempfile.mkstemp(dir=args.out.parent, prefix=args.out.name, suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
        os.replace(tmp, args.out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(args.out)


if __name__ == "__main__":
    main()
