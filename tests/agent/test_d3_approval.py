"""D3 사람 확인: 멈춤, 승인 결정 검사, 재개 (#58)."""

import json
import sys

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from fabtrace.agent.graph import AgentConfig, apply_decision, build_graph, check_decision, recursion_limit

PROPOSED = ["L-0003", "L-0004", "L-0005"]
KNOWN = {f"L-{i:04d}" for i in range(1, 11)}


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
