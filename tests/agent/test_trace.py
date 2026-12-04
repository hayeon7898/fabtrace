from fabtrace.agent.trace import Tracer, read_trace, without_timing


def test_events_roundtrip_through_jsonl(tmp_path):
    path = tmp_path / "runs" / "trace.jsonl"
    t = Tracer(path)
    t.tool("commonality", {"pattern": "Edge-Ring"}, result_id="commonality:abc123", summary={"q": 0.01},
           elapsed_s=0.2)
    t.llm(mode="replay", model="m", request_key="k1", request={"messages": []},
          response={"content": []}, usage={"input_tokens": 10, "output_tokens": 2}, elapsed_s=0.0)
    t.tool("trace_lot", {"lot_id": "L9"}, error="ValueError: 이력에 없는 로트")

    events = read_trace(path)
    assert events == t.events
    assert [e["seq"] for e in events] == [0, 1, 2]
    assert [e["kind"] for e in events] == ["tool", "llm", "tool"]
    assert t.count() == 3 and t.count("tool") == 2 and t.count("llm") == 1
    assert events[2]["error"].startswith("ValueError")


def test_same_path_starts_fresh(tmp_path):
    path = tmp_path / "trace.jsonl"
    Tracer(path).tool("monitor", {})
    t = Tracer(path)
    t.tool("monitor", {})
    assert len(read_trace(path)) == 1


def test_memory_only_and_without_timing():
    t = Tracer()
    t.tool("monitor", {}, elapsed_s=1.5)
    (e,) = without_timing(t.events)
    assert "elapsed_s" not in e and e["tool"] == "monitor"
