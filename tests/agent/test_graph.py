import inspect

import pytest

from fabtrace.agent.graph import AgentConfig, describe_problem, propose_containment
from fabtrace.agent.tools import TOOL_SPECS, Toolkit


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
