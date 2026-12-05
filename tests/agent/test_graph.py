import inspect
import json
import sys

import pytest

from fabtrace.agent.graph import (CAP_MESSAGE, REPORT_SPEC, REPORT_TOOL, AgentConfig, describe_problem,
                                  propose_containment, run_investigation)
from fabtrace.agent.tools import TOOL_SPECS, Toolkit
from fabtrace.agent.trace import Tracer


@pytest.mark.parametrize("spec", TOOL_SPECS, ids=lambda s: s["name"])
def test_tool_specs_match_toolkit_signatures(spec):
    """API 도구 정의의 인자와 필수 여부가 Toolkit 메서드와 같다."""
    params = inspect.signature(getattr(Toolkit, spec["name"])).parameters
    params = {n: p for n, p in params.items() if n != "self"}
    schema = spec["input_schema"]
    assert set(schema["properties"]) == set(params)
    required = {n for n, p in params.items() if p.default is inspect.Parameter.empty}
    assert set(schema.get("required", [])) == required


def test_tool_specs_cover_all_tools():
    assert [s["name"] for s in TOOL_SPECS] == list(Toolkit.TOOLS)


def test_config_rejects_zero_cap():
    with pytest.raises(ValueError):
        AgentConfig(max_tool_calls=0)
    assert AgentConfig().to_dict()["harness"] is True


def test_d2_describes_s1_excursion(kit):
    d2 = describe_problem(kit)
    assert any(x["pattern"] == "Edge-Ring" for x in d2["excursions"])
    assert "Edge-Ring" in d2["problem"] and d2["monitor_id"] in d2["problem"]
    assert d2["monitor_id"] in kit.store


def test_d3_proposal_matches_contain_tool(kit, s1):
    d2 = describe_problem(kit)
    d3 = propose_containment(kit, d2["excursions"])
    edge = [p for p in d3["proposal"] if p["pattern"] == "Edge-Ring"]
    assert edge and edge[0]["unit"] == s1.chamber
    x = edge[0]
    expected = kit.call("contain", unit=s1.chamber, pattern="Edge-Ring", window=x["window"])
    assert x["lots"] == expected["lots"] and x["contain_id"] == expected["result_id"]
    assert set(x["lots"]) <= set(d3["proposed_lots"])
    assert x["commonality_id"] in kit.store


def test_d3_without_significant_unit_holds_nothing(kit):
    # 정상 패턴 구간: 유의한 챔버가 없으면 보류하지 않는다
    d3 = propose_containment(kit, [{"pattern": "Loc", "window": [1, 3]}])
    (entry,) = d3["proposal"]
    assert entry["unit"] is None and entry["lots"] == [] and d3["proposed_lots"] == []


# ---------------------------------------------------------------------- D4 반복
EDGE = {"pattern": "Edge-Ring", "window": [13, 18]}


@pytest.fixture
def no_api(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)


def run(kit, llm, config=AgentConfig()):
    return run_investigation(kit, llm, config)


def _results(message):
    return [b for b in message["content"] if b["type"] == "tool_result"]


def test_d4_ends_when_agent_stops_calling_tools(kit, scripted, no_api):
    llm = scripted(scripted.text("첫 분석으로 충분하다."))
    out = run(kit, llm)
    assert out["tool_calls"] == 0 and not out["stopped_by_cap"] and out["verified"]
    assert out["approved_lots"] == out["proposed_lots"] and out["proposed_lots"]
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user", "assistant"]  # D4, 보고서
    first = llm.requests[0]
    assert first["tools"] == TOOL_SPECS and "최대 12번" in first["system"]
    assert "[D2 문제 기술]" in first["messages"][0]["content"] and out["monitor_id"] in first["messages"][0]["content"]


def test_d4_loops_until_cap_then_reports(kit, scripted, no_api):
    llm = scripted()
    llm.responses = [lambda req: llm.call(("commonality", EDGE | {"unit": "tool"}))]
    out = run(kit, llm, AgentConfig(max_tool_calls=3))
    assert out["tool_calls"] == 3 and out["stopped_by_cap"]
    assert len(llm.d4_requests) == 3  # 상한에 닿으면 에이전트를 다시 부르지 않는다
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user"] + ["assistant", "user"] * 3 + ["assistant"]  # 마지막은 보고서
    for m in out["messages"][2::2]:
        (r,) = _results(m)
        assert not r.get("is_error") and json.loads(r["content"])["unit"] == "tool"


def test_calls_beyond_cap_in_one_turn_get_error_results(kit, scripted, no_api):
    llm = scripted()
    llm.responses = [llm.call(("monitor", {}), ("trace_lot", {"lot_id": "L-0001"}), ("monitor", {"chamber": True}))]
    out = run(kit, llm, AgentConfig(max_tool_calls=2))
    results = _results(out["messages"][-2])
    assert len(results) == 3  # 모든 tool_use에 결과가 있다
    assert results[2]["is_error"] and results[2]["content"] == CAP_MESSAGE.format(max_tool_calls=2)
    assert out["tool_calls"] == 2 and out["stopped_by_cap"]


def test_bad_tool_args_return_error_and_agent_continues(kit, scripted, no_api):
    llm = scripted()
    llm.responses = [llm.call(("commonality", {"pattern": "Edge-Rng", "window": [13, 18]})),
                     llm.call(("commonality", EDGE)),
                     scripted.text("ETCH 챔버가 원인 후보다.")]
    out = run(kit, llm)
    bad, good = _results(out["messages"][2]), _results(out["messages"][4])
    assert bad[0]["is_error"] and "알 수 없는 패턴" in bad[0]["content"]
    assert not good[0].get("is_error") and "result_id" in json.loads(good[0]["content"])
    assert out["tool_calls"] == 2 and not out["stopped_by_cap"]
    assert llm.requests[1]["messages"][-1]["content"][0]["is_error"]  # 에이전트가 오류를 봤다


def test_unknown_tool_name_is_an_error_result(kit, scripted, no_api):
    llm = scripted()
    llm.responses = [llm.call(("delete_lots", {})), scripted.text("끝")]
    out = run(kit, llm)
    (r,) = _results(out["messages"][2])
    assert r["is_error"] and "알 수 없는 도구" in r["content"]


def test_trace_has_d2_d3_and_d4_tool_calls(s1_run, genealogy, fab, scripted, no_api):
    tracer = Tracer()
    kit = Toolkit(s1_run[2], genealogy, fab.start_date, tracer=tracer)
    llm = scripted()
    llm.responses = [llm.call(("exposure", {"unit": "ETCH-03/B"} | EDGE)), scripted.text("끝")]
    out = run(kit, llm)
    n_d3 = sum(1 + (p["unit"] is not None) for p in out["proposal"])
    assert tracer.count("tool") == 1 + n_d3 + out["tool_calls"]
    assert tracer.events[0]["tool"] == "monitor"



# ---------------------------------------------------------------------- 보고서
REPORT = {"summary": "ETCH-03/B가 Edge-Ring 원인이다.",
          "causes": [{"unit": "ETCH-03/B", "pattern": "Edge-Ring", "window": [13, 18], "lift": 3.42, "q": 1e-6,
                      "statement": "q < 0.05로 유의한 1위다.", "cited": ["commonality:abc123"]}],
          "cause_undetermined": False,
          "containment": {"statement": "승인 목록 유지", "cited": ["contain:def456"]},
          "next_actions": ["ETCH-03/B 점검"]}


def test_report_is_submitted_with_forced_tool(kit, scripted, no_api):
    llm = scripted(scripted.text("ETCH-03/B가 원인이다."), report=REPORT)
    out = run_investigation(kit, llm)
    assert out["report"] == REPORT and out["verified"]
    last = llm.requests[-1]
    assert last["tool_choice"] == {"type": "tool", "name": REPORT_TOOL}
    assert last["tools"] == TOOL_SPECS + [REPORT_SPEC]
    # 텍스트 응답 뒤에는 새 사용자 메시지로 보고서를 요청한다
    assert [m["role"] for m in last["messages"]] == ["user", "assistant", "user"]
    assert f"승인된 보류 로트는 {len(out['approved_lots'])}개다(자동 승인)" in last["messages"][-1]["content"][0]["text"]
    assert out["messages"][-1]["role"] == "assistant"


def test_report_after_cap_joins_tool_results_message(kit, scripted, no_api):
    llm = scripted()
    llm.responses = [lambda req: llm.call(("monitor", {}))]
    run_investigation(kit, llm, AgentConfig(max_tool_calls=1))
    msgs = llm.requests[-1]["messages"]
    roles = [m["role"] for m in msgs]
    assert all(a != b for a, b in zip(roles, roles[1:]))  # 같은 역할이 이어지지 않는다
    blocks = msgs[-1]["content"]
    assert blocks[0]["type"] == "tool_result" and blocks[-1]["type"] == "text"


def test_report_without_submit_call_fails(kit, scripted, no_api):
    class NoReport(scripted):
        def create(self, *a, tool_choice=None, **k):
            return self.text("보고서 대신 텍스트") if tool_choice else super().create(*a, tool_choice=tool_choice, **k)

    with pytest.raises(RuntimeError, match=REPORT_TOOL):
        run_investigation(kit, NoReport(scripted.text("끝")))


def test_report_spec_requires_citations():
    schema = REPORT_SPEC["input_schema"]
    assert set(schema["required"]) == {"summary", "causes", "cause_undetermined", "containment", "next_actions"}
    assert {"cited", "lift", "q"} <= set(schema["properties"]["causes"]["items"]["required"])
    assert schema["properties"]["containment"]["required"] == ["statement", "cited"]
    assert "lots" not in schema["properties"]["containment"]["properties"]  # 보류 로트는 코드가 정한다
