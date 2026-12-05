"""D3 사람 확인: 멈춤, 승인 결정 검사, 재개 (#58)."""

import json
import sys

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from fabtrace.agent.graph import (AgentConfig, Investigation, apply_decision, build_graph, check_decision,
                                  final_containment, recursion_limit)
from fabtrace.agent.tools import Toolkit

PROPOSED = ["L-0003", "L-0004", "L-0005"]
KNOWN = {f"L-{i:04d}" for i in range(1, 11)}
REPORT_BASE = {"summary": "s", "causes": [], "cause_undetermined": True, "next_actions": []}


@pytest.fixture
def no_api(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)


# ---------------------------------------------------------------------- 승인 결정 검사
def test_approve_keeps_proposal():
    d = check_decision({"action": "approve", "note": "확인함"}, PROPOSED, KNOWN)
    assert d == {"action": "approve", "add": [], "remove": [], "note": "확인함"}
    assert apply_decision(PROPOSED, d) == PROPOSED


def test_modify_adds_and_removes():
    d = check_decision({"action": "modify", "add": ["L-0009", "L-0009"], "remove": ["L-0004"]}, PROPOSED, KNOWN)
    assert d["add"] == ["L-0009"] and d["remove"] == ["L-0004"]
    assert apply_decision(PROPOSED, d) == ["L-0003", "L-0005", "L-0009"]


@pytest.mark.parametrize("decision,match", [
    ({"action": "ok"}, "action"),
    ("approve", "action"),
    ({"action": "approve", "add": ["L-0009"]}, "modify"),
    ({"action": "modify"}, "add나 remove"),
    ({"action": "modify", "add": ["L-9999"]}, "이력에 없는 로트"),
    ({"action": "modify", "add": ["L-0003"]}, "이미 제안에 있는"),
    ({"action": "modify", "remove": ["L-0009"]}, "제안에 없는 로트"),
    ({"action": "approve", "lots": PROPOSED}, "알 수 없는 키"),
])
def test_bad_decisions_are_rejected(decision, match):
    with pytest.raises(ValueError, match=match):
        check_decision(decision, PROPOSED, KNOWN)


# ---------------------------------------------------------------------- 그래프에서 멈춤
def _graph(kit, llm, saver):
    return build_graph(kit, llm, AgentConfig(), checkpointer=saver)


def _cfg(thread="t1"):
    return {"configurable": {"thread_id": thread}, "recursion_limit": recursion_limit(AgentConfig())}


def test_graph_needs_checkpointer_unless_auto(kit, scripted):
    with pytest.raises(ValueError, match="checkpointer"):
        build_graph(kit, scripted(scripted.text("끝")), AgentConfig())
    build_graph(kit, scripted(scripted.text("끝")), AgentConfig(auto_approve=True))


def test_graph_pauses_at_d3_with_proposal(kit, scripted, no_api):
    llm = scripted(scripted.text("끝"))
    g = _graph(kit, llm, InMemorySaver())
    g.invoke({"fab": {"scenario": "s1", "seed": 42}}, _cfg())
    snap = g.get_state(_cfg())
    assert snap.next == ("d3_approve",)
    (intr,) = [i for t in snap.tasks for i in t.interrupts]
    req = intr.value
    assert req["stage"] == "d3_approval" and req["proposed_lots"] == snap.values["proposed_lots"]
    assert req["proposal"][0]["commonality_id"] and req["proposal"][0]["contain_id"]
    json.dumps(req)  # 화면이나 다른 프로세스로 넘길 수 있다
    assert llm.requests == []  # 승인 전에는 LLM을 부르지 않는다
    assert snap.values["fab"] == {"scenario": "s1", "seed": 42}


def test_resume_with_modified_lots(kit, scripted, no_api):
    llm = scripted(scripted.text("끝"))
    g = _graph(kit, llm, InMemorySaver())
    g.invoke({}, _cfg())
    proposed = g.get_state(_cfg()).values["proposed_lots"]
    extra = sorted(set(kit.genealogy["lot_id"]) - set(proposed))[0]
    out = g.invoke(Command(resume={"action": "modify", "add": [extra], "remove": [proposed[0]]}), _cfg())
    assert out["approved_lots"] == sorted(set(proposed[1:]) | {extra})
    assert out["approval"]["by"] == "human" and out["approval"]["add"] == [extra]
    assert out["report"] and len(llm.requests) == 2  # D4 한 번, 보고서 한 번


def test_auto_approve_does_not_pause(kit, scripted, no_api):
    g = build_graph(kit, scripted(scripted.text("끝")), AgentConfig(auto_approve=True), checkpointer=InMemorySaver())
    out = g.invoke({}, _cfg())
    assert out["approved_lots"] == out["proposed_lots"] and out["approval"]["by"] == "auto"
    assert not g.get_state(_cfg()).next


# ---------------------------------------------------------------------- Investigation
def test_investigation_approve_path(kit, scripted, no_api):
    inv = Investigation(kit, scripted(scripted.text("끝")))
    state = inv.start({"scenario": "s1", "seed": 42})
    assert inv.pending["proposed_lots"] == state["proposed_lots"] and not inv.done
    out = inv.resume({"action": "approve"})
    assert inv.done and inv.pending is None
    assert out["approved_lots"] == out["proposed_lots"] and out["report"]


def test_investigation_modify_path(kit, scripted, no_api):
    inv = Investigation(kit, scripted(scripted.text("끝")))
    proposed = inv.start()["proposed_lots"]
    out = inv.resume({"action": "modify", "remove": proposed[:1], "note": "재검사 완료"})
    assert out["approved_lots"] == proposed[1:]
    assert out["approval"] == {"action": "modify", "add": [], "remove": proposed[:1], "note": "재검사 완료",
                               "by": "human"}


def test_bad_decision_keeps_investigation_paused(kit, scripted, no_api):
    inv = Investigation(kit, scripted(scripted.text("끝")))
    inv.start()
    with pytest.raises(ValueError, match="이력에 없는 로트"):
        inv.resume({"action": "modify", "add": ["L-NOPE"]})
    assert inv.pending is not None  # 고쳐서 다시 재개할 수 있다
    assert inv.resume({"action": "approve"})["report"]


def test_resume_and_start_misuse(kit, scripted, no_api):
    inv = Investigation(kit, scripted(scripted.text("끝")))
    with pytest.raises(RuntimeError, match="기다리고 있지 않다"):
        inv.resume({"action": "approve"})
    inv.start()
    with pytest.raises(RuntimeError, match="이미 시작"):
        inv.start()


def test_auto_approve_investigation_finishes_in_start(kit, scripted, no_api):
    inv = Investigation(kit, scripted(scripted.text("끝")), AgentConfig(auto_approve=True))
    out = inv.start()
    assert inv.done and out["approval"]["by"] == "auto"


def test_other_worker_resumes_with_shared_checkpointer(s1_run, genealogy, fab, scripted, no_api):
    """멈춘 조사를 그래프와 Toolkit을 새로 만든 쪽(다른 워커)이 같은 체크포인터와 조사 ID로 이어받는다."""
    saver = InMemorySaver()  # 실제 분산 환경에서는 공유 체크포인터
    kit1 = Toolkit(s1_run[2], genealogy, fab.start_date)
    first = Investigation(kit1, scripted(scripted.text("끝")), checkpointer=saver)
    paused = first.start({"scenario": "s1", "seed": 42})

    kit2 = Toolkit(s1_run[2], genealogy, fab.start_date)  # 저장소가 빈 새 Toolkit
    llm2 = scripted(scripted.text("끝"))
    second = Investigation(kit2, llm2, checkpointer=saver, thread_id=first.thread_id)
    assert second.pending["proposed_lots"] == paused["proposed_lots"]
    assert second.state["fab"] == {"scenario": "s1", "seed": 42}
    out = second.resume({"action": "approve"})
    assert second.done and out["report"] and len(llm2.requests) == 2

    # 앞 워커가 만든 결과 ID는 새 저장소에 없지만, 같은 인자로 다시 부르면 같은 ID가 나온다
    p = next(x for x in paused["proposal"] if x["unit"])
    assert p["commonality_id"] not in kit2.store
    again = kit2.call("commonality", pattern=p["pattern"], window=p["window"])
    assert again["result_id"] == p["commonality_id"]


# ---------------------------------------------------------------------- 최종 보류 목록
def test_final_lots_equal_approved_or_modified_lots(kit, scripted, no_api):
    """승인하면 제안 목록, 수정하면 수정 목록이 보고서의 최종 보류 목록이다 (#58 완료 기준)."""
    approved = Investigation(kit, scripted(scripted.text("끝")))
    approved.start()
    out = approved.resume({"action": "approve"})
    assert out["containment"]["final_lots"] == out["proposed_lots"] and out["containment"]["added_lots"] == []

    modified = Investigation(kit, scripted(scripted.text("끝")))
    proposed = modified.start()["proposed_lots"]
    extra = sorted(set(kit.genealogy["lot_id"]) - set(proposed))[:2]
    out = modified.resume({"action": "modify", "add": extra, "remove": proposed[:1]})
    assert out["containment"]["final_lots"] == sorted(set(proposed[1:]) | set(extra)) == out["approved_lots"]


def test_cited_contain_result_adds_lots(kit, scripted, no_api):
    """D4에서 부른 contain 결과를 보고서가 인용하면 그 로트가 승인 목록에 더해진다."""
    args = {"unit": "ETCH-03", "pattern": "Edge-Ring", "window": [10, 20]}
    llm = scripted()
    llm.responses = [llm.call(("contain", args)), scripted.text("설비 전체를 보류한다.")]
    inv = Investigation(kit, llm, AgentConfig(auto_approve=True))

    def report(req):  # D4 도구 결과에서 contain 결과 ID를 읽어 인용한다
        rid = json.loads(req["messages"][2]["content"][0]["content"])["result_id"]
        return REPORT_BASE | {"containment": {"statement": "설비 전체", "cited": [rid, "contain:ffffff"]}}
    llm.report = report
    out = inv.start()
    c = out["containment"]
    tool_lots = set(kit.store.get(c["added_from"][0]).summary["lots"])
    assert set(c["final_lots"]) == set(out["approved_lots"]) | tool_lots
    assert c["added_lots"] == sorted(tool_lots - set(out["approved_lots"])) and c["added_lots"]
    assert c["ignored_cited"] == ["contain:ffffff"]


def test_final_containment_ignores_non_contain_and_unknown(kit):
    c = kit.call("commonality", pattern="Edge-Ring", window=[13, 18])
    out = final_containment(kit, ["L-0001"], [c["result_id"], "monitor:abcdef", c["result_id"]])
    assert out == {"final_lots": ["L-0001"], "added_lots": [], "added_from": [], "ignored_cited": ["monitor:abcdef"]}


def test_brief_and_report_prompt_show_human_decision(kit, scripted, no_api):
    llm = scripted(scripted.text("끝"))
    inv = Investigation(kit, llm)
    proposed = inv.start()["proposed_lots"]
    inv.resume({"action": "modify", "remove": proposed[:1], "note": "재검사 완료"})
    brief = llm.requests[0]["messages"][0]["content"]
    assert "(사람 승인), 추가 0개, 제외 1개" in brief and "승인 메모: 재검사 완료" in brief
    assert "사람 승인" in llm.requests[-1]["messages"][-1]["content"][-1]["text"]
