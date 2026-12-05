import inspect

import pytest

from fabtrace.agent.graph import AgentConfig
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
