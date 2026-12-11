import argparse
import json
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .answer_eval import _answer_metrics, _AnswerRecord, _mean_known, _ratio
from .pricing import p95


@dataclass
class _Record(_AnswerRecord):
    # 这题最后用的是哪一组的回答：固定流程作答就用它，拒答才交给模型自己查。
    source: str
    # 固定流程这一题的结果（None 表示作答，否则是拒答或调用失败的原因），看得出是因为什么转交的。
    fixed_reason: str | None
    cost: float | None
    cost_upper_bound: bool


_BASE_FIELDS = [f.name for f in fields(_AnswerRecord)]


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _cost_of(row: dict[str, Any]) -> tuple[float | None, bool]:
    """取一题的花费和“是否只是上限”。旧版报告没有 cost_upper_bound：缓存输入量已知时花费是精确值，
    未知时旧版按零缓存算，说不准是不是上限，只能记为未知。"""
    cost = row.get("cost")
    if "cost_upper_bound" in row:
        return cost, bool(row["cost_upper_bound"])
    if cost is not None and row.get("cached_prompt_tokens", 0) is None:
        return None, False
    return cost, False


def _combine(fixed: dict[str, Any], agent: dict[str, Any] | None) -> _Record:
    """固定流程作答就用它；拒答（含调用失败）再交给对照组，花费和耗时两段相加。"""
    # 早于加价格参数的固定流程结果没有 cost 字段，按花费未知处理。
    if agent is None:
        row = {name: fixed[name] for name in _BASE_FIELDS}
        cost, upper = _cost_of(fixed)
        return _Record(**row, source="fixed", fixed_reason=None, cost=cost, cost_upper_bound=upper)
    row = {name: agent[name] for name in _BASE_FIELDS}
    # 转交的题两段都花了：花费、耗时和各类 token 都把两段相加，任一段未知则合计未知。
    for key in ("seconds", "prompt_tokens", "completion_tokens"):
        first, second = fixed.get(key), agent.get(key)
        row[key] = None if first is None or second is None else first + second
    (fixed_cost, fixed_upper), (agent_cost, agent_upper) = _cost_of(fixed), _cost_of(agent)
    cost = None if fixed_cost is None or agent_cost is None else fixed_cost + agent_cost
    upper = fixed_upper or agent_upper
    row["cached"] = fixed["cached"] and agent["cached"]
    return _Record(**row, source="agent", fixed_reason=fixed["reason"], cost=cost, cost_upper_bound=upper)


def _summarize(rows: list[_Record]) -> dict[str, object]:
    costs = [r.cost for r in rows if r.cost is not None]
    seconds = [r.seconds for r in rows]
    return _answer_metrics(rows) | {
        "handoff_rate": _ratio(sum(r.source == "agent" for r in rows), len(rows)),
        "mean_cost": _ratio(sum(costs), len(costs)),
        "p95_cost": p95(costs),
        "unknown_cost_queries": len(rows) - len(costs),
        "cost_upper_bound_queries": sum(r.cost is not None and r.cost_upper_bound for r in rows),
        "mean_prompt_tokens": _mean_known([r.prompt_tokens for r in rows]),
        "mean_completion_tokens": _mean_known([r.completion_tokens for r in rows]),
        "unknown_token_queries": sum(r.prompt_tokens is None or r.completion_tokens is None for r in rows),
        "mean_seconds": _ratio(sum(seconds), len(seconds)),
        "p95_seconds": p95(seconds),
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分级：固定流程先答，拒答的题交给模型自己查")
    parser.add_argument("--fixed", type=Path, required=True, help="answer_eval 的输出文件")
    parser.add_argument("--agent", type=Path, required=True, help="agent_eval 的输出文件")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    fixed, agent = _load(args.fixed), _load(args.agent)
    fixed_config, agent_config = fixed["config"], agent["config"]
    if "top" not in fixed_config or "max_turns" not in agent_config:
        # 两个位置传反或都传同一类结果时，同一笔花费会被加两次。
        raise SystemExit("--fixed 要传 answer_eval 的结果，--agent 要传 agent_eval 的结果")
    if fixed_config["mode"] != agent_config["mode"] or fixed_config["mode"] not in ("normal", "no-gold"):
        raise SystemExit("两份结果的模式必须相同，且是 normal 或 no-gold")
    if (fixed_config["source_run"], fixed_config["source_config"]) != (
        agent_config["source_run"],
        agent_config["source_config"],
    ):
        # 只比文件名不够：不同目录下的同名检索文件会混进来，所以连检索配置（含法条库指纹）一起比。
        raise SystemExit("两份结果必须来自同一份检索结果（source_run 或 source_config 不同）")
    if fixed_config["min_score"] is not None:
        raise SystemExit("固定流程结果用了 --min-score，分级只接受不设门槛的结果")
    for name, report in (("--fixed", fixed), ("--agent", agent)):
        if any({"conditional", "missing_facts", "missing_law"} - q.keys() for q in report["queries"]):
            # 旧报告的回答规则只有“能答/不能答”两种，和分情况回答的新规则不能混在一起算。
            raise SystemExit(f"{name} 是改成三种回答状态之前的旧报告，请用新版重跑后再分级")
    agent_rows = {q["query_id"]: q for q in agent["queries"]}
    if {q["query_id"] for q in fixed["queries"]} != agent_rows.keys():
        raise SystemExit("两份结果的题目不一致")
    for q in fixed["queries"]:
        other = agent_rows[q["query_id"]]
        if (q["question"], q["gold_ids"]) != (other["question"], other["gold_ids"]):
            raise SystemExit(f"第 {q['query_id']} 题的题干或标准答案在两份结果里不一致")
    rows = [_combine(q, None if q["answered"] else agent_rows[q["query_id"]]) for q in fixed["queries"]]
    metrics = _summarize(rows)
    result = {
        "config": {
            "mode": fixed_config["mode"],
            "fixed_run": args.fixed.name,
            "agent_run": args.agent.name,
            "fixed_config": fixed_config,
            "agent_config": agent_config,
        },
        "metrics": metrics,
        "queries": [asdict(r) for r in rows],
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path("runs") / f"{stamp}-tier-{fixed_config['mode']}-{Path(fixed_config['source_run']).stem}.json"
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    print(f"{fixed_config['mode']} {json.dumps(metrics, ensure_ascii=False)} {path}")


if __name__ == "__main__":
    main()
