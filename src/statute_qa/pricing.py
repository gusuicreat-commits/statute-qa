import argparse
import math
from collections.abc import Sequence
from typing import Protocol

# 一次调用接口报告的用量：输入、输出、缓存输入、推理 token；接口没报的项为 None。
Usage = tuple[int | None, int | None, int | None, int | None]


class PriceSource(Protocol):
    """单价来源：评测命令的参数，或服务里配置的单价。"""

    @property
    def price_in(self) -> float | None: ...
    @property
    def price_out(self) -> float | None: ...
    @property
    def price_cached(self) -> float | None: ...


def add_price_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--price-in", type=float, help="每百万非缓存输入 token 的美元价格")
    parser.add_argument("--price-out", type=float, help="每百万输出 token 的美元价格")
    parser.add_argument("--price-cached", type=float, help="每百万缓存输入 token 的美元价格")


def check_price_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    prices = (args.price_in, args.price_out, args.price_cached)
    if any(p is not None for p in prices) and any(p is None for p in prices):
        # 只给一部分单价时，缺的那类会被当成免费，花费算少；要算钱就三个都给。
        parser.error("--price-in、--price-out 和 --price-cached 要么都给，要么都不给")
    if not all(p is None or (math.isfinite(p) and p >= 0) for p in prices):
        parser.error("--price-in、--price-out 和 --price-cached 必须是有限的非负数")


def cost(usages: Sequence[Usage], args: PriceSource) -> float | None:
    """逐轮算钱再相加；没给单价、任何一轮输入或输出用量未知、或缓存输入超过总输入（用量自相矛盾）时
    记为未知。缓存输入量未知的轮（接口没报，或旧缓存没存这一项）把全部输入按两种输入单价里较高的一种算，
    得到的是花费上限，用 cached_unknown 标出来。"""
    price_in, price_out, price_cached = args.price_in, args.price_out, args.price_cached
    if price_in is None or price_out is None or price_cached is None or not usages:
        return None
    total = 0.0
    for prompt, completion, cached, _ in usages:
        if prompt is None or completion is None or (cached is not None and cached > prompt):
            return None
        if cached is None:
            total += prompt * max(price_in, price_cached) + completion * price_out
        else:
            total += (prompt - cached) * price_in + cached * price_cached + completion * price_out
    return total / 1e6


def cached_unknown(usages: Sequence[Usage]) -> bool:
    """有任何一轮不知道缓存输入量：这题的花费按没命中缓存算，是上限，不是实际值。"""
    return any(cached is None for _, _, cached, _ in usages)


def p95(values: Sequence[float]) -> float | None:
    """第 95 百分位：升序后取第 ceil(0.95n) 个值。"""
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None
