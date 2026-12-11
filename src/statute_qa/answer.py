import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .data import Article
from .llm import ChatClient, Completion


def build_messages(question: str, articles: list[Article]) -> list[dict[str, str]]:
    system = (
        "你是帮普通人看法条的助手。只能依据下面给出的法条回答，不能使用自己记得的法律知识，不能编造条文。"
        "用不懂法律的人也能看懂的话作答，每个结论后用[编号]标出依据，在 citations 中逐字摘录对应法条的原文。"
        '按情况把 status 设为三种之一：法条和题中事实都够，直接回答，设为 "answer"，missing 留空；'
        '法条够、但结论取决于题中没交代的事实，设为 "conditional"，分情况回答（如果……就……），'
        '在 missing 中列出需要补充的事实（例如是否签了书面合同）；给出的法条不涵盖问题的关键点，设为 "refuse"，'
        "不下结论，在回答和 missing 中说明缺少哪方面的法条。只输出一个 JSON 对象，格式示例：\n"
        '{"status": "answer", "answer": "……[1]。", "citations": [{"ref": 1, "quote": "从第 1 条原文里逐字摘的一句话"}],'
        ' "missing": []}'
    )
    sources = "\n".join(f"[{n}] {a.name}\n{a.content}" for n, a in enumerate(articles, 1))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"问题：{question}\n\n法条：\n{sources}"},
    ]


# 直接回答 / 缺事实时分情况回答 / 法条不涵盖关键点时不答。
STATUSES = ("answer", "conditional", "refuse")


def parse_reply(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, start.start())
        except ValueError:
            continue
        if not isinstance(obj, dict) or obj.get("status") not in STATUSES:
            return None
        if not isinstance(obj.get("answer"), str) or not isinstance(obj.get("citations"), list):
            return None
        if not all(
            isinstance(c, dict) and type(c.get("ref")) is int and isinstance(c.get("quote"), str)
            for c in obj["citations"]
        ):
            return None
        if not isinstance(obj.get("missing"), list) or not all(isinstance(s, str) for s in obj["missing"]):
            return None
        return obj
    return None


@dataclass(frozen=True)
class Checked:
    answered: bool
    reason: str | None
    answer: str
    valid_refs: tuple[int, ...]
    invalid_citations: int
    bad_refs: tuple[int, ...]
    missing: tuple[str, ...]
    # 每条摘录：(编号, 模型摘的原文, 是否核对通过)，留给人工复核。
    citations: tuple[tuple[int, str, bool], ...] = ()
    # 回答正文里实际标出的编号（去重、升序）；只在列表里摘了却没在正文用到的不算。
    answer_refs: tuple[int, ...] = ()
    # 模型说结论取决于题中没交代的事实、分情况作答（status 为 conditional）。
    conditional: bool = False


MIN_QUOTE_CHARS = 6


def _quoted_from(quote: str, content: str) -> bool:
    """摘录去空白后能在正文里逐字找到。原文自带省略号时整段照抄也算，所以先按整段找。
    找不到再按省略号切段：每一段都要至少 MIN_QUOTE_CHARS 个字、逐字出现，并且按原文
    先后顺序出现；首尾的省略号只表示截取，切出的空段不算。"""
    trimmed = re.sub(r"^(?:…+|\.{3,})|(?:…+|\.{3,})$", "", quote)
    for whole in (quote, trimmed):
        if len(whole) >= MIN_QUOTE_CHARS and whole in content:
            return True
    parts = [p for p in re.split(r"…+|\.{3,}", quote) if p]
    if not parts or any(len(p) < MIN_QUOTE_CHARS for p in parts):
        return False
    start = 0
    for part in parts:
        found = content.find(part, start)
        if found < 0:
            return False
        start = found + len(part)
    return True


def check(reply: dict[str, Any] | None, articles: list[Article] | Mapping[int, Article]) -> Checked:
    if reply is None:
        return Checked(False, "format_error", "", (), 0, (), ())
    refs = [int(n) for n in re.findall(r"\[(-?\d+)\]", reply["answer"])]
    sources = dict(enumerate(articles, 1)) if isinstance(articles, list) else articles
    contents = {ref: "".join(a.content.split()) for ref, a in sources.items() if ref > 0}
    valid = []
    verdicts = []
    for citation in reply["citations"]:
        ref = citation["ref"]
        refs.append(ref)
        quote = "".join(citation["quote"].split())
        ok = ref in contents and _quoted_from(quote, contents[ref])
        verdicts.append((ref, citation["quote"], ok))
        if ok:
            valid.append(ref)
    bad = tuple(sorted(set(refs) - contents.keys()))
    marked = {int(n) for n in re.findall(r"\[(-?\d+)\]", reply["answer"])}
    reason = None
    if bad:
        reason = "bad_ref"
    elif reply["status"] == "refuse":
        reason = "model_refused"
    elif not valid:
        reason = "no_valid_citation"
    elif not marked or not marked <= set(valid):
        # 正文里标的每个编号都要有一条核对通过的原文摘录。
        reason = "unsupported_ref"
    return Checked(
        reason is None,
        reason,
        reply["answer"],
        tuple(valid),
        len(reply["citations"]) - len(valid),
        bad,
        tuple(reply["missing"]),
        tuple(verdicts),
        tuple(sorted(marked)),
        reply["status"] == "conditional",
    )


def answer_question(
    client: ChatClient, question: str, articles: list[Article], *, reasoning_effort: str | None = None
) -> tuple[Checked, Completion]:
    messages = build_messages(question, articles)
    # 不设推理强度时按原样调用：请求体（温度 0）和缓存键都和以前一样，已有缓存继续命中。
    completion = (
        client.complete(messages, reasoning_effort=reasoning_effort) if reasoning_effort else client.complete(messages)
    )
    return check(parse_reply(completion.text), articles), completion
