import json

import pytest
from fakes import FakeChatClient

from statute_qa.answer import Checked, answer_question, build_messages, check, parse_reply
from statute_qa.data import Article
from statute_qa.llm import Completion

REPLY = {
    "status": "answer",
    "answer": "工资要按月支付[1]。",
    "citations": [{"ref": 1, "quote": "工资应当按月支付。"}],
    "missing": [],
}


def test_prompt_preserves_question_and_source_text(articles: list[Article]) -> None:
    system, user = build_messages("工资\n如何支付？", articles[:2])
    assert system["role"] == "system" and all(k in system["content"] for k in REPLY)
    assert user == {
        "role": "user",
        "content": "问题：工资\n如何支付？\n\n法条：\n"
        "[1] 劳动法工资条款\n工资应当按月支付。\n不得拖欠工资。\n[2] 继承条款\n继承开始后，遗产由继承人继承。",
    }


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "答复如下：{}。以上。"])
def test_parse_first_complete_object(wrapper: str) -> None:
    reply = REPLY | {"answer": '须说明 "}" 的含义[1]。'}
    assert parse_reply(wrapper.format(json.dumps(reply)) + "{}") == reply


@pytest.mark.parametrize("text", ["", "还缺事实", '{"answer":', '{"status":"answer"}', "{} " + json.dumps(REPLY)])
def test_parse_bad_json_or_incomplete_schema(text: str) -> None:
    assert parse_reply(text) is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("status", "yes"),
        ("answer", None),
        ("citations", {}),
        ("citations", ["引用"]),
        ("citations", [{"ref": True, "quote": "原文"}]),
        ("citations", [{"ref": 1}]),
        ("citations", [{"ref": 1, "quote": 42}]),
        ("missing", "合同"),
        ("missing", [False]),
    ],
)
def test_parse_rejects_wrong_field_types(key: str, value: object) -> None:
    assert parse_reply(json.dumps(REPLY | {key: value})) is None


def test_valid_quote_across_whitespace(articles: list[Article]) -> None:
    reply = REPLY | {"citations": [{"ref": 1, "quote": "按月\t支付。 不得拖欠\n工资。"}]}
    expected = Checked(
        True, None, str(REPLY["answer"]), (1,), 0, (), (), ((1, "按月\t支付。 不得拖欠\n工资。", True),), (1,)
    )
    assert check(reply, articles) == expected


@pytest.mark.parametrize(
    "citations", [[], [{"ref": 1, "quote": "工  资\t应当按"}], [{"ref": 2, "quote": "工资应当按月支付。"}]]
)
def test_no_valid_quote_refuses(articles: list[Article], citations: list[dict[str, object]]) -> None:
    checked = check(REPLY | {"citations": citations}, articles)
    assert not checked.answered and checked.reason == "no_valid_citation"
    assert checked.valid_refs == () and checked.invalid_citations == len(citations)


def test_out_of_range_in_answer_and_in_citations(articles: list[Article]) -> None:
    for answer, ref, bad, invalid in [("见[0]、[8]。", 1, (0, 8), 0), ("见[1]。", -1, (-1,), 1)]:
        citations = [{"ref": 1, "quote": "工资应当按月支付。"}, {"ref": ref, "quote": "不得拖欠工资"}]
        checked = check(REPLY | {"answer": answer, "citations": citations}, articles)
        assert not checked.answered and checked.reason == "bad_ref"
        assert checked.bad_refs == bad and checked.invalid_citations == invalid
        assert checked.valid_refs == ((1,) if invalid else (1, 1))


def test_refusal_keeps_missing_and_format_errors_do_not_retry(articles: list[Article]) -> None:
    missing = ["是否签了书面合同"]
    text = json.dumps(
        REPLY | {"status": "refuse", "answer": "还需要知道是否签了书面合同。", "citations": [], "missing": missing}
    )
    client = FakeChatClient({"合同？": Completion(text, 1, 2, 0.5, False), "工资？": Completion("??", 3, 4, 1, False)})
    checked, completion = answer_question(client, "合同？", articles)
    assert checked == Checked(False, "model_refused", "还需要知道是否签了书面合同。", (), 0, (), tuple(missing))
    assert completion == client.replies["合同？"]
    checked, _ = answer_question(client, "工资？", articles)
    assert checked == Checked(False, "format_error", "", (), 0, (), ())
    assert client.calls == ["合同？", "工资？"]


def test_conditional_answer_counts_as_answered_and_keeps_missing_facts(articles: list[Article]) -> None:
    missing = ["工资是否已经到了约定的支付日"]
    reply = REPLY | {"status": "conditional", "answer": "如果已到支付日，应当支付[1]。", "missing": missing}
    checked = check(reply, articles)
    assert checked.answered and checked.reason is None and checked.conditional
    assert checked.missing == tuple(missing)
    assert not check(REPLY, articles).conditional


@pytest.mark.parametrize("answer", ["应当按月支付。", "见[1][2]。", "见[2]。"])
def test_every_marked_ref_needs_a_verified_quote(articles: list[Article], answer: str) -> None:
    reply = REPLY | {"answer": answer, "citations": [{"ref": 1, "quote": "工资应当按月支付。"}]}
    checked = check(reply, articles)
    assert not checked.answered and checked.reason == "unsupported_ref" and checked.valid_refs == (1,)


def test_quote_not_used_in_answer_is_not_an_answer_ref(articles: list[Article]) -> None:
    reply = {
        "status": "answer",
        "answer": "按月支付[1]。",
        "citations": [{"ref": 1, "quote": "工资应当按月支付"}, {"ref": 2, "quote": "遗产由继承人继承"}],
        "missing": [],
    }
    checked = check(reply, [articles[0], articles[1]])
    assert checked.answered and checked.valid_refs == (1, 2) and checked.answer_refs == (1,)


@pytest.mark.parametrize(
    ("quote", "ok"),
    [
        ("工资应当按月……不得拖欠工资", True),
        ("工资应当按月 ... 不得拖欠工资。", True),
        ("不得拖欠工资……工资应当按月", False),  # 顺序颠倒
        ("工资应当按月……工资。", False),  # 有一段不足 6 个字
        ("工资应当按月……拖欠的工钱全额", False),  # 有一段原文里没有
        ("……", False),
        ("……工资应当按月支付", True),  # 首尾省略号只表示截取
        ("不得拖欠工资……", True),
        ("……工资。", False),
    ],
)
def test_quote_with_ellipsis_needs_each_part_verbatim_and_in_order(
    articles: list[Article], quote: str, ok: bool
) -> None:
    checked = check(REPLY | {"citations": [{"ref": 1, "quote": quote}]}, articles)
    assert checked.answered is ok and checked.citations == ((1, quote, ok),)


def test_quote_keeps_ellipsis_that_is_in_the_article_itself() -> None:
    article = Article(
        id=1,
        name="专利法实施细则第十七条",
        content="（2019）……号执行裁定。并不得使用“如权利要求……所述的……”一类的引用语",
    )
    for quote in [
        "不得使用“如权利要求……所述的……”一类的引用语",
        "……不得使用“如权利要求……所述的……”一类的",
        "……号执行裁定",
    ]:
        checked = check(REPLY | {"citations": [{"ref": 1, "quote": quote}]}, [article])
        assert checked.answered and checked.citations == ((1, quote, True),)
