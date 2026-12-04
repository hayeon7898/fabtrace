import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fabtrace.agent.tools import ResultStore, Toolkit, ToolResult, result_id, to_jsonable

TOOLS_PY = Path(__file__).resolve().parents[2] / "src" / "fabtrace" / "agent" / "tools.py"


def test_result_id_is_deterministic_and_order_free():
    a = result_id("commonality", {"pattern": "Edge-Ring", "window": [13, 18]})
    b = result_id("commonality", {"window": (13, 18), "pattern": "Edge-Ring"})
    assert a == b
    assert a.startswith("commonality:") and len(a.split(":")[1]) == 6


def test_result_id_changes_with_args_and_tool():
    base = {"pattern": "Edge-Ring", "window": [13, 18]}
    a = result_id("commonality", base)
    assert result_id("commonality", base | {"window": [13, 19]}) != a
    assert result_id("exposure", base) != a


def test_store_rejects_collision_and_unknown_id():
    store = ResultStore()
    store.put(ToolResult("x:000000", "x", {"a": 1}, {}, None))
    store.put(ToolResult("x:000000", "x", {"a": 1}, {}, None))  # 같은 입력은 괜찮다
    with pytest.raises(RuntimeError, match="충돌"):
        store.put(ToolResult("x:000000", "x", {"a": 2}, {}, None))
    with pytest.raises(KeyError, match="없는 결과 ID"):
        store.get("x:ffffff")


class _Counting(Toolkit):
    TOOLS = ("echo",)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = 0

    def echo(self, value: int, scale: int = 1) -> dict:
        def compute():
            self.calls += 1
            return value * scale, {"value": np.int64(value * scale)}
        return self._run("echo", {"value": value, "scale": scale}, compute)


def _kit(cls=_Counting):
    preds = pd.DataFrame({"wafer_id": ["W1"], "pred_pattern": ["none"], "true_pattern": ["none"]})
    gen = pd.DataFrame({"wafer_id": ["W1"], "step": ["S"], "tool": ["T"], "chamber": ["T/A"],
                        "lot_id": ["L1"], "ts": [pd.Timestamp("2026-01-01")]})
    return cls(preds, gen, "2026-01-01")


def test_toolkit_keeps_only_predictions():
    kit = _kit()
    assert list(kit.predictions.columns) == ["wafer_id", "pred_pattern"]
    with pytest.raises(ValueError, match="pred_pattern"):
        Toolkit(pd.DataFrame({"wafer_id": ["W1"]}), kit.genealogy, "2026-01-01")


def test_same_call_reuses_result_and_output_is_json():
    kit = _kit()
    a = kit.call("echo", value=3)
    b = kit.call("echo", value=3, scale=1)  # 기본값을 채우면 같은 입력
    assert a == b and kit.calls == 1
    assert json.loads(json.dumps(a)) == {"result_id": a["result_id"], "value": 3}
    assert kit.store.get(a["result_id"]).raw == 3
    with pytest.raises(ValueError, match="알 수 없는 도구"):
        kit.call("delete_everything")


def test_to_jsonable_converts_numpy_and_timestamps():
    out = to_jsonable({"a": np.float64(0.5), "b": (np.int64(1), pd.Timestamp("2026-01-02 03:00")), "c": [True]})
    assert out == {"a": 0.5, "b": [1, "2026-01-02T03:00:00"], "c": [True]}
    json.dumps(out)


def test_tools_module_does_not_import_langgraph():
    assert "langgraph" not in TOOLS_PY.read_text()


def test_tracer_records_every_call_including_cached_and_errors():
    from fabtrace.agent.trace import Tracer

    tracer = Tracer()
    kit = _kit()
    kit.tracer = tracer
    kit.call("echo", value=2)
    kit.call("echo", value=2)
    with pytest.raises(ValueError):
        kit.call("nope", x=1)
    with pytest.raises(TypeError):
        kit.call("echo", wrong=1)

    assert tracer.count("tool") == 4
    first, second, unknown, bad = tracer.events
    assert first["result_id"] == second["result_id"] and first["summary"] == {"value": 2}
    assert (first["cached"], second["cached"]) == (False, True)
    assert unknown["error"].startswith("ValueError") and unknown["result_id"] is None
    assert bad["error"].startswith("TypeError") and bad["args"] == {"wrong": 1}
    json.dumps(tracer.events)
