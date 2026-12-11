import json
from dataclasses import dataclass, field
from time import perf_counter

import httpx

from .answer import Checked, check, parse_reply
from .data import Article
from .llm import BadResponse, ChatClient, Completion, ToolCall
from .repealed import is_repealed
from .retrieve.base import Retriever

_SYSTEM = (
    "你是帮普通人看法条的助手。先用 search 搜索，再用 read 读法条原文，然后作答。"
    "只能依据工具查到的法条原文回答，不能使用自己记得的法律知识，不能编造条文。"
    "用不懂法律的人也能看懂的话作答，每个结论后用[编号]标出依据，在 citations 中逐字摘录对应法条的原文。"
    '按情况把 status 设为三种之一：法条和题中事实都够，直接回答，设为 "answer"，missing 留空；'
    '法条够、但结论取决于题中没交代的事实，设为 "conditional"，分情况回答（如果……就……），'
    '在 missing 中列出需要补充的事实（例如是否签了书面合同）；库里查不到涵盖问题关键点的法条，设为 "refuse"，'
    "不下结论，在回答和 missing 中说明缺少哪方面的法条。只输出一个 JSON 对象，格式示例：\n"
    '{"status": "answer", "answer": "……[1]。", "citations": [{"ref": 1, "article_id": 123, "quote": "逐字摘录"}],'
    ' "missing": []}'
)

_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "用关键词检索法条，返回 id、名称和正文前 80 字。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "按 id 获取法条原文，一次最多 5 条。",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 5}},
                "required": ["ids"],
                "additionalProperties": False,
            },
        },
    },
]


class AgentTools:
    def __init__(self, retriever: Retriever, articles: list[Article]) -> None:
        self._retriever = retriever
        self._current = {a.id: a for a in articles if not is_repealed(a)}
        self._repealed_count = len(articles) - len(self._current)

    def _article(self, article_id: int, excluded_ids: frozenset[int]) -> Article | None:
        return None if article_id in excluded_ids else self._current.get(article_id)

    def search(
        self, query: str, limit: int = 10, *, excluded_ids: frozenset[int] = frozenset()
    ) -> list[dict[str, object]]:
        limit = min(limit, 20)
        # 多取至多被挡住的条数，一次搜索就能保留足够的正分结果。
        (hits,) = self._retriever.search_batch([query], limit + self._repealed_count + len(excluded_ids))
        visible = [a for hit in hits if (a := self._article(hit.article_id, excluded_ids)) is not None]
        return [{"id": a.id, "name": a.name, "content": a.content[:80]} for a in visible[:limit]]

    def read(self, ids: list[int], *, excluded_ids: frozenset[int] = frozenset()) -> list[dict[str, object]]:
        if len(ids) > 5:
            return [{"error": "read 一次最多读取 5 条法条"}]
        results: list[dict[str, object]] = []
        for article_id in ids:
            article = self._article(article_id, excluded_ids)
            if article is None:
                results.append({"id": article_id, "error": f"法条 {article_id} 不存在"})
            else:
                results.append({"id": article_id, "name": article.name, "content": article.content})
        return results


@dataclass
class AgentResult:
    checked: Checked
    completions: list[Completion] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    read_ids: list[int] = field(default_factory=list)
    article_ids_by_ref: dict[int, int] = field(default_factory=dict)
    citation_article_ids: list[int] = field(default_factory=list)
    failed_seconds: float | None = None
    # 已经执行、但还没随下一次成功的模型调用送出的 read 结果；送出后才算“读到”。
    unsent_read_ids: list[int] = field(default_factory=list)
    # 失败那一轮接口报告的用量；连接或 HTTP 错误拿不到用量时为 None。
    failed_usage: tuple[int | None, int | None, int | None, int | None] | None = None


def _run_tool(call: ToolCall, tools: AgentTools, excluded_ids: frozenset[int], result: AgentResult) -> object:
    try:
        args = json.loads(call.arguments)
    except ValueError:
        return {"error": "工具参数必须是合法 JSON"}
    if not isinstance(args, dict):
        return {"error": "工具参数必须是 JSON 对象"}
    if call.name == "search":
        query, limit = args.get("query"), args.get("limit", 10)
        if set(args) - {"query", "limit"} or not isinstance(query, str) or not query.strip():
            return {"error": "search 需要非空字符串 query，可选参数是 limit"}
        if type(limit) is not int or limit < 1:
            return {"error": "search 的 limit 必须是正整数"}
        result.search_queries.append(query)
        return tools.search(query, limit, excluded_ids=excluded_ids)
    if call.name == "read":
        ids = args.get("ids")
        if set(args) != {"ids"} or not isinstance(ids, list) or not all(type(i) is int for i in ids):
            return {"error": "read 的 ids 必须是整数数组"}
        if len(ids) > 5:
            return {"error": "read 一次最多读取 5 条法条"}
        reads = tools.read(ids, excluded_ids=excluded_ids)
        result.unsent_read_ids.extend(i for i, row in zip(ids, reads, strict=True) if "content" in row)
        return reads
    return {"error": f"未知工具 {call.name}"}


def _check_reply(text: str, tools: AgentTools, excluded_ids: frozenset[int], result: AgentResult) -> Checked:
    reply = parse_reply(text)
    if reply is None or any(type(c.get("article_id")) is not int for c in reply["citations"]):
        return check(None, [])
    ids_by_ref: dict[int, set[int]] = {}
    for citation in reply["citations"]:
        article_id = citation["article_id"]
        ids_by_ref.setdefault(citation["ref"], set()).add(article_id)
        result.citation_article_ids.append(article_id)
    # 没有唯一可见法条的编号不进入映射，由 check 按越界编号处理。
    articles: dict[int, Article] = {}
    for ref, ids in ids_by_ref.items():
        if ref > 0 and len(ids) == 1:
            (article_id,) = ids
            article = tools._article(article_id, excluded_ids)
            if article is not None:
                articles[ref] = article
    result.article_ids_by_ref = {ref: a.id for ref, a in articles.items()}
    return check(reply, articles)


def answer_question(
    client: ChatClient,
    question: str,
    tools: AgentTools,
    *,
    excluded_ids: frozenset[int] = frozenset(),
    reasoning_effort: str | None = None,
    max_turns: int = 30,
) -> AgentResult:
    messages: list[dict[str, object]] = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"问题：{question}"},
    ]
    result = AgentResult(Checked(False, "turn_limit", "", (), 0, (), ()))
    for _ in range(max_turns):
        start = perf_counter()
        try:
            completion = client.complete(messages, tools=_TOOLS, reasoning_effort=reasoning_effort)
        except (httpx.HTTPError, BadResponse) as exc:
            result.checked = Checked(False, "call_error", "", (), 0, (), ())
            result.failed_seconds = perf_counter() - start
            result.failed_usage = exc.usage if isinstance(exc, BadResponse) else None
            if result.failed_usage is not None:
                # 接口报告了这一轮的用量，说明请求（连同上一轮读到的法条）已经送到模型手里。
                result.read_ids.extend(result.unsent_read_ids)
                result.unsent_read_ids.clear()
            break
        result.completions.append(completion)
        result.read_ids.extend(result.unsent_read_ids)
        result.unsent_read_ids.clear()
        if not completion.tool_calls:
            result.checked = _check_reply(completion.text, tools, excluded_ids, result)
            break
        messages.append(
            {
                "role": "assistant",
                "content": completion.text or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in completion.tool_calls
                ],
            }
        )
        for call in completion.tool_calls:
            output = _run_tool(call, tools, excluded_ids, result)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(output, ensure_ascii=False)}
            )
    return result
