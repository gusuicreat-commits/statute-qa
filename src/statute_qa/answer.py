import hashlib
import inspect
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .data import Article
from .llm import ChatClient, Completion


def missing_rule(source: str) -> str:
    """缺事实和缺法条分两个清单填：缺法条一律不算作答，不靠模型自己贴的标签。固定流程和对照组共用。"""
    return (
        "先想清楚提问的人要的核心结论是什么，提问里直接问到的每一问都算。依据不足时不要硬下结论，按两种情况填写："
        "核心结论取决于题中没交代的事实时，分情况回答（如果……就……），"
        "在 missing_facts 中列出需要补充的事实（例如是否签了书面合同）；"
        f"{source}里没有得出核心结论所必需的规定时，不下结论，在回答中说明，并在 missing_law 中写明缺少哪方面的法条。"
        "已经依据法条答出核心结论、只是细节或延伸问题缺规定的，在回答里说明即可，不要写进 missing_law。"
        "没有缺的，两个列表都留空。只输出一个 JSON 对象，格式示例：\n"
    )


def build_messages(question: str, articles: list[Article]) -> list[dict[str, str]]:
    system = (
        "你是帮普通人看法条的助手。只能依据下面给出的法条回答，不能使用自己记得的法律知识，不能编造条文。"
        "用不懂法律的人也能看懂的话作答，每个结论后用[编号]标出依据，在 citations 中逐字摘录对应法条的原文。"
        + missing_rule("给出的法条")
        + '{"answer": "……[1]。", "citations": [{"ref": 1, "quote": "从第 1 条原文里逐字摘的一句话"}],'
        ' "missing_facts": [], "missing_law": []}'
    )
    sources = "\n".join(f"[{n}] {a.name}\n{a.content}" for n, a in enumerate(articles, 1))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"问题：{question}\n\n法条：\n{sources}"},
    ]


def parse_reply(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, start.start())
        except ValueError:
            continue
        if not isinstance(obj, dict):
            return None
        if not isinstance(obj.get("answer"), str) or not isinstance(obj.get("citations"), list):
            return None
        if not all(
            isinstance(c, dict) and type(c.get("ref")) is int and isinstance(c.get("quote"), str)
            for c in obj["citations"]
        ):
            return None
        for key in ("missing_facts", "missing_law"):
            if not isinstance(obj.get(key), list) or not all(isinstance(s, str) for s in obj[key]):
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
    missing_facts: tuple[str, ...] = ()
    missing_law: tuple[str, ...] = ()
    # 每条摘录：(编号, 模型摘的原文, 是否核对通过)，留给人工复核。
    citations: tuple[tuple[int, str, bool], ...] = ()
    # 回答正文里实际标出的编号（去重、升序）；只在列表里摘了却没在正文用到的不算。
    answer_refs: tuple[int, ...] = ()

    @property
    def conditional(self) -> bool:
        """作答了，但结论取决于题中没交代的事实（分情况回答）。"""
        return self.answered and bool(self.missing_facts)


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
        return Checked(False, "format_error", "", (), 0, ())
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
    elif reply["missing_law"]:
        # 缺回答必需的法条就不算作答，不管回答里写了多少。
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
        tuple(reply["missing_facts"]),
        tuple(reply["missing_law"]),
        tuple(verdicts),
        tuple(sorted(marked)),
    )


# 回答规则的版本：由提示词里的作答规则和判定代码（解析、摘录核对、作答判定）算出，改了任何一处就会变。
# 评测报告记下它，分级拒绝合并两种规则下的报告。
ANSWER_RULE = hashlib.sha256(
    "\n".join(
        [missing_rule("{source}"), f"MIN_QUOTE_CHARS={MIN_QUOTE_CHARS}"]
        + [inspect.getsource(f) for f in (parse_reply, Checked, _quoted_from, check)]
    ).encode()
).hexdigest()[:12]


def answer_question(
    client: ChatClient, question: str, articles: list[Article], *, reasoning_effort: str | None = None
) -> tuple[Checked, Completion]:
    messages = build_messages(question, articles)
    # 不设推理强度时按原样调用：请求体（温度 0）和缓存键都和以前一样，已有缓存继续命中。
    completion = (
        client.complete(messages, reasoning_effort=reasoning_effort) if reasoning_effort else client.complete(messages)
    )
    return check(parse_reply(completion.text), articles), completion
