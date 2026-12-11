import json
from pathlib import Path

import httpx
import pytest
from fakes import FakeChatClient

from statute_qa import answer_eval
from statute_qa.answer import ANSWER_RULE
from statute_qa.data import Article, corpus_hash, load_queries
from statute_qa.llm import BadResponse, Completion
from statute_qa.repealed import REPEALED_DOCUMENTS, law_name


@pytest.fixture
def run_file(tmp_path: Path, raw: Path, articles: list[Article]) -> Path:
    rankings: dict[int, list[tuple[int, float]]] = {
        4: [(55, 0.4), (39, 0.2), (17, 0.1)],
        7: [(73, 3), (55, 2), (17, 1)],
        15: [(17, 3), (24, 2), (39, 1.5)],
        19: [(17, 0.5), (55, 0.45), (39, 0.4)],
        22: [(24, 3), (73, 2.9), (17, 0.4), (39, 0.3)],
    }
    rows = [
        {
            "query_id": q.id,
            "question": q.text,
            "gold_ids": q.gold_ids,
            "hits": [{"article_id": i, "score": s} for i, s in rankings[q.id]],
        }
        for q in load_queries(raw / "queries.json")
        if q.id in rankings
    ]
    assert [r["query_id"] for r in rows] == [19, 15, 4, 7, 22]
    config = {"retriever": "fixture", "corpus_size": len(articles), "corpus_sha256": corpus_hash(articles)}
    path = tmp_path / "retrieval.json"
    path.write_text(json.dumps({"config": config, "queries": rows}), encoding="utf-8")
    return path


def reply(answer: str, quotes: list[tuple[int, str]], missing_law: str = "", missing_fact: str = "") -> str:
    return json.dumps(
        {
            "answer": answer,
            "missing_facts": [missing_fact] if missing_fact else [],
            "missing_law": [missing_law] if missing_law else [],
            "citations": [{"ref": ref, "quote": quote} for ref, quote in quotes],
        }
    )


@pytest.mark.parametrize("mode", ["normal", "no-gold"])
def test_answer_eval(
    mode: str,
    run_file: Path,
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_EFFORT", raising=False)
    wage = (1, "工资应当按月支付。")
    wrong = (2, "法条中找不到这句话。")
    client = FakeChatClient(
        {
            "离职后如何追讨工资？": Completion(
                reply("见[1][2]。", [wage, (2, "遗产由继承人继承"), wrong]), 20, 7, 2, False
            ),
            "押金什么时候退？": Completion(
                reply("见[1]。", [wage], missing_fact="合同约定的退还时间"), 40, 9, 20, True
            ),
            "由谁清理遗产？": Completion(
                reply("见[9]。", [(1, "遗产管理人应当清理遗产"), (9, "不存在的引用")]), 10, 4, 1, False
            ),
            "遗产归谁？\n谁来管理？": Completion(
                reply("给出的法条不涉及遗嘱。", [], "遗嘱继承的规定"), 30, 5, 3, False
            ),
        }
    )
    monkeypatch.setattr(answer_eval, "client_from_env", lambda: client)
    answer_eval.main(
        [
            *("--run", str(run_file), "--mode", mode, "--top", "2", "--min-score", "0.5", "--data-dir", str(raw)),
            *("--price-in", "2", "--price-out", "4", "--price-cached", "1"),
        ]
    )
    (path,) = (tmp_path / "runs").glob(f"*Z-answer-{mode}-retrieval.json")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and path.name in lines[0]
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["config"] == {
        "mode": mode,
        "model": "test-chat",
        "effort": None,
        "answer_rule": ANSWER_RULE,
        "endpoint_host": "fake.example",
        "top": 2,
        "min_score": 0.5,
        "limit": None,
        "workers": 3,
        "price_in": 2,
        "price_out": 4,
        "price_cached": 1,
        "source_run": run_file.name,
        "source_config": json.loads(run_file.read_text())["config"],
    }
    rows = result["queries"]
    assert [r["query_id"] for r in rows] == [4, 7, 15, 19, 22]
    assert all(r["mode"] == mode for r in rows) and rows[-1]["question"] == "遗产归谁？\n谁来管理？"
    assert rows[0]["reason"] == "low_score" and "借款要按期还吗？" not in client.calls
    assert rows[0]["prompt_tokens"] is None and rows[0]["seconds"] == 0
    assert rows[3] == {
        "query_id": 19,
        "question": "押金什么时候退？",
        "mode": mode,
        "candidate_ids": [17, 55],
        "gold_ids": [39],
        "answered": True,
        "conditional": True,
        "reason": None,
        "answer": "见[1]。",
        "valid_article_ids": [17],
        "answer_article_ids": [17],
        "invalid_citations": 0,
        "bad_refs": [],
        "missing_facts": ["合同约定的退还时间"],
        "missing_law": [],
        "citations": [{"ref": 1, "article_id": 17, "quote": "工资应当按月支付。", "valid": True}],
        "prompt_tokens": 40,
        "completion_tokens": 9,
        "seconds": 20,
        "cached": True,
        "cost": pytest.approx((40 * 2 + 9 * 4) / 1e6),
        # 假回复没报缓存输入量，花费按没命中缓存算，是上限。
        "cost_upper_bound": True,
    }
    if mode == "normal":
        assert rows[2]["valid_article_ids"] == [17, 24] and rows[2]["invalid_citations"] == 1
        assert rows[-1]["missing_law"] == ["遗嘱继承的规定"]
        assert len(client.calls) == 4
        assert result["metrics"] == {
            "num_queries": 5,
            "answer_rate": 2 / 5,
            "conditional_answer_rate": 1 / 5,
            "call_error_rate": 0,
            "model_refusal_rate_among_replies": 1 / 4,
            "refusal_reasons": {"bad_ref": 1, "model_refused": 1, "low_score": 1},
            "valid_citation_rate": 4 / 6,
            "answered_gold_hit_rate": 1 / 2,
            "answered_gold_citation_rate": 1 / 3,
            "mean_prompt_tokens": (20 + 40 + 10 + 30) / 4,
            "mean_completion_tokens": (7 + 9 + 4 + 5) / 4,
            "unknown_token_calls": 0,
            # 耗时和花费按发出过调用的 4 题算，缓存命中的题沿用首次耗时（20 秒）。
            "mean_seconds": (2 + 20 + 1 + 3) / 4,
            "p95_seconds": 20,
            "mean_cost": pytest.approx((68 + 116 + 36 + 80) / 4 / 1e6),
            "p95_cost": pytest.approx(116 / 1e6),
            "cost_upper_bound_queries": 4,
            "calls": 3,
            "cache_hits": 1,
            "answer_rate_with_gold_candidate": 1 / 4,
        }
    else:
        assert all(set(r["candidate_ids"]).isdisjoint(r["gold_ids"]) for r in rows)
        assert [r["candidate_ids"] for r in rows] == [[39, 17], [55, 17], [24, 39], [17, 55], [17, 39]]
        assert len(client.calls) == 3 and rows[-1]["question"] not in client.calls
        assert result["metrics"] == {
            "num_queries": 5,
            "answer_rate": 1 / 5,
            "conditional_answer_rate": 1 / 5,
            "call_error_rate": 0,
            "model_refusal_rate_among_replies": 0,
            "refusal_reasons": {"bad_ref": 1, "no_valid_citation": 1, "low_score": 2},
            "valid_citation_rate": 1 / 6,
            "answered_gold_hit_rate": 0,
            "answered_gold_citation_rate": 0,
            "mean_prompt_tokens": 70 / 3,
            "mean_completion_tokens": 20 / 3,
            "unknown_token_calls": 0,
            "mean_seconds": (2 + 20 + 1) / 3,
            "p95_seconds": 20,
            "mean_cost": pytest.approx((68 + 116 + 36) / 3 / 1e6),
            "p95_cost": pytest.approx(116 / 1e6),
            "cost_upper_bound_queries": 3,
            "calls": 2,
            "cache_hits": 1,
        }


def test_optional_threshold_and_limit(
    run_file: Path, raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    client = FakeChatClient({"押金什么时候退？": Completion("坏 JSON", None, None, 0.4, False)})
    monkeypatch.setattr(answer_eval, "client_from_env", lambda: client)
    answer_eval.main(["--run", str(run_file), "--limit", "1", "--data-dir", str(raw)])
    (path,) = (tmp_path / "runs").glob("*.json")
    result = json.loads(path.read_text())
    assert client.calls == ["押金什么时候退？"] and result["metrics"]["refusal_reasons"] == {"format_error": 1}
    assert result["config"]["min_score"] is None and result["config"]["top"] == 5
    assert result["metrics"]["mean_prompt_tokens"] is None and result["metrics"]["valid_citation_rate"] is None


@pytest.mark.parametrize(("key", "value"), [("corpus_size", 99), ("corpus_sha256", "wrong-hash")])
def test_corpus_mismatch_stops_before_call(
    run_file: Path,
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: object,
) -> None:
    monkeypatch.chdir(tmp_path)
    source = json.loads(run_file.read_text())
    source["config"][key] = value
    run_file.write_text(json.dumps(source))
    monkeypatch.setattr(answer_eval, "client_from_env", lambda: pytest.fail("校验失败后仍然创建了客户端"))
    with pytest.raises(SystemExit, match="法条库.*不一致"):
        answer_eval.main(["--run", str(run_file), "--data-dir", str(raw)])
    assert not (tmp_path / "runs").exists()


def test_call_error_is_recorded_and_run_continues(
    run_file: Path, raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    ok = Completion(reply("见[1]。", [(1, "工资应当按月支付。")]), 5, 5, 1, False)
    client = FakeChatClient({"押金什么时候退？": httpx.ConnectError("断连"), "离职后如何追讨工资？": ok})
    monkeypatch.setattr(answer_eval, "client_from_env", lambda: client)
    answer_eval.main(["--run", str(run_file), "--limit", "2", "--data-dir", str(raw)])
    (path,) = (tmp_path / "runs").glob("*.json")
    rows = json.loads(path.read_text())["queries"]
    assert [(r["query_id"], r["reason"]) for r in rows] == [(15, None), (19, "call_error")]


def _q(gold: int, hit: int) -> dict[str, object]:
    return {"query_id": gold * 100 + hit, "gold_ids": [gold], "hits": [{"article_id": hit, "score": 1.0}]}


def test_unrelated_candidates_share_no_law_with_question(articles: list[Article]) -> None:
    corpus = {a.id: a for a in articles}
    # 题号 0..3；按“往后数一半”找候选，和本题标准答案或本题候选涉及同一部法律的跳过。
    queries = [_q(17, 17), _q(24, 24), _q(73, 24), _q(39, 24)]
    picked = answer_eval._candidates(queries, "unrelated", 1, corpus)
    assert [[h["article_id"] for h in hits] for hits in picked] == [[24], [17], [17], [17]]


def test_unrelated_stops_when_every_other_question_shares_a_law(articles: list[Article]) -> None:
    corpus = {a.id: a for a in articles}
    with pytest.raises(SystemExit, match="找不到"):
        answer_eval._candidates([_q(17, 24), _q(24, 17)], "unrelated", 1, corpus)


def test_repealed_interpretations_never_reach_the_model(articles: list[Article]) -> None:
    old = Article(90, "最高人民法院关于适用《担保法》若干问题的解释第三十九条", "旧规定")
    new = Article(91, "最高人民法院关于适用《民法典》有关担保制度的解释第十六条", "新规定")
    corpus = {a.id: a for a in [*articles, old, new]}
    query = {"query_id": 1, "gold_ids": [17], "hits": [{"article_id": i, "score": 1.0} for i in (90, 17, 91, 24)]}
    for mode, expected in [("normal", [17, 91]), ("no-gold", [91, 24])]:
        assert [h["article_id"] for h in answer_eval._candidates([query], mode, 2, corpus)[0]] == expected


def test_law_name_drops_article_number() -> None:
    assert law_name(Article(1, "中华人民共和国刑法第二百九十三条之一", "")) == "中华人民共和国刑法"
    assert law_name(Article(2, "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）第四十五条", "")) == (
        "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）"
    )


def test_unrelated_rejects_min_score(run_file: Path, raw: Path) -> None:
    with pytest.raises(SystemExit):
        answer_eval.main(["--run", str(run_file), "--mode", "unrelated", "--min-score", "0.1", "--data-dir", str(raw)])


def test_repealed_list_matches_corpus_names() -> None:
    # 名称须与库里写法逐字一致，否则过滤悄悄失效；用真实法条库时检查每一项都能找到。
    corpus = Path("data/raw/corpus.jsonl")
    if not corpus.exists():
        pytest.skip("没有完整法条库")
    from statute_qa.data import load_corpus

    present = {law_name(a) for a in load_corpus(corpus)}
    assert REPEALED_DOCUMENTS - present == set()


def test_failed_call_keeps_reported_usage_and_cost(
    run_file: Path, raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    truncated = BadResponse("回复被截断")
    truncated.usage = (100, 20, 50, None)
    ok = Completion(reply("见[1]。", [(1, "工资应当按月支付。")]), 5, 5, 1, False)
    client = FakeChatClient({"押金什么时候退？": truncated, "离职后如何追讨工资？": ok})
    monkeypatch.setattr(answer_eval, "client_from_env", lambda: client)
    prices = ["--price-in", "2", "--price-out", "4", "--price-cached", "1"]
    answer_eval.main(["--run", str(run_file), "--limit", "2", "--data-dir", str(raw), *prices])
    (path,) = (tmp_path / "runs").glob("*.json")
    failed = json.loads(path.read_text())["queries"][1]
    assert failed["reason"] == "call_error" and (failed["prompt_tokens"], failed["completion_tokens"]) == (100, 20)
    # (100 − 50) × 2 + 50 × 1 + 20 × 4 = 230
    assert failed["cost"] == pytest.approx(230 / 1e6)


def test_llm_effort_is_passed_and_recorded(
    run_file: Path, raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_EFFORT", "high")
    ok = Completion(reply("见[1]。", [(1, "工资应当按月支付。")]), 5, 5, 1, False)
    client = FakeChatClient({"押金什么时候退？": ok, "离职后如何追讨工资？": ok})
    monkeypatch.setattr(answer_eval, "client_from_env", lambda: client)
    answer_eval.main(["--run", str(run_file), "--limit", "2", "--data-dir", str(raw)])
    (path,) = (tmp_path / "runs").glob("*.json")
    assert json.loads(path.read_text())["config"]["effort"] == "high" and client.efforts == ["high", "high"]
