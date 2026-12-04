"""도구 출력이 같은 입력의 analysis 함수 결과와 같은가 (스펙 06 완료 기준 1)."""

import json

import pytest

from fabtrace.analysis import chamber_monitor
from fabtrace.analysis.commonality import analyze, window_population
from fabtrace.analysis.containment import DEFAULT_BUFFER_HOURS
from fabtrace.analysis.exposure import estimate_exposure
from fabtrace.analysis.pipeline import DEFECT_PATTERNS, contain_finding
from fabtrace.analysis.spc import detect


def _roundtrip(x):
    return json.loads(json.dumps(x))


def test_monitor_matches_detect(kit, s1_run, genealogy, fab):
    preds = s1_run[2]
    out = kit.call("monitor")
    assert out == _roundtrip(out)
    assert out["patterns"] == DEFECT_PATTERNS
    expected = [(p, [s, e]) for p in DEFECT_PATTERNS for s, e in detect(preds, genealogy, p, fab.start_date)[1]]
    assert [(x["pattern"], x["window"]) for x in out["excursions"]] == expected
    assert any(x["pattern"] == "Edge-Ring" for x in out["excursions"])
    assert "chamber_alarms" not in out


def test_monitor_chamber_alarms_match_chamber_monitor(kit, s1_run, genealogy, fab):
    preds = s1_run[2]
    patterns = ["Edge-Ring", "Center"]
    out = kit.call("monitor", patterns=patterns, chamber=True)
    centers = {p: float(detect(preds, genealogy, p, fab.start_date)[0]["center"].iloc[0]) for p in patterns}
    cm = chamber_monitor.monitor(preds, genealogy, fab.start_date, patterns, centers=centers)
    aw = chamber_monitor.alarm_windows(cm.alarms, genealogy, fab.start_date)
    got = [(a["pattern"], a["chamber"], a["fab_out_window"], a["alarm_days"]) for a in out["chamber_alarms"]]
    want = [(a["pattern"], a["chamber"], [a["fab_out_start"], a["fab_out_end"]], a["alarm_days"])
            for a in aw.to_dict("records")]
    assert got == want and got
    assert out["min_alarm_days"] == chamber_monitor.MIN_ALARM_DAYS


@pytest.mark.parametrize("unit,exclude", [("chamber", []), ("tool", []), ("chamber", ["ETCH-03/B"])])
def test_commonality_matches_analyze(kit, s1_run, genealogy, fab, unit, exclude):
    preds = s1_run[2]
    out = kit.call("commonality", pattern="Edge-Ring", window=[13, 18], unit=unit, exclude=exclude, top_k=30)
    assert out == _roundtrip(out)
    res = analyze(preds, genealogy, (13, 18), fab.start_date, "Edge-Ring", unit=unit, exclude=exclude)
    b = res["B"]
    names = (b["chamber"] if unit == "chamber" else b["unit"]).tolist()
    assert [r["unit"] for r in out["ranking"]] == names
    assert [r["q"] for r in out["ranking"]] == b["q"].tolist()
    assert [r["lift"] for r in out["ranking"]] == b["lift"].tolist()
    assert out["significant"] == [n for n, s in zip(names, b["significant"]) if s]
    assert out["population"] == len(res["population"])
    assert out["defects"] == int(res["population"]["is_defect"].sum())


def test_commonality_finds_s1_cause_and_keeps_raw(kit, s1):
    out = kit.call("commonality", pattern="Edge-Ring", window=[13, 18], top_k=3)
    assert len(out["ranking"]) == 3
    assert out["ranking"][0]["unit"] == s1.chamber and out["ranking"][0]["significant"]
    raw = kit.store.get(out["result_id"]).raw
    assert len(raw["B"]) == out["units_tested"] > 3  # 저장소에는 전체 순위가 있다


def test_commonality_id_ignores_exclude_order(kit):
    a = kit.call("commonality", pattern="Edge-Ring", window=[13, 18], exclude=["CMP-02/A", "ETCH-03/B"])
    b = kit.call("commonality", pattern="Edge-Ring", window=(13, 18), exclude=["ETCH-03/B", "CMP-02/A"])
    assert a["result_id"] == b["result_id"]


@pytest.mark.parametrize("args,match", [
    ({"pattern": "Edge-Rng", "window": [13, 18]}, "알 수 없는 패턴"),
    ({"pattern": "Edge-Ring", "window": [18, 13]}, "늦음"),
    ({"pattern": "Edge-Ring", "window": [13, 18], "unit": "lot"}, "알 수 없는 단위"),
    ({"pattern": "Edge-Ring", "window": [13, 18], "exclude": ["ETCH-09/A"]}, "이력에 없는 단위"),
])
def test_commonality_rejects_bad_args(kit, args, match):
    with pytest.raises(ValueError, match=match):
        kit.call("commonality", **args)


def _population(s1_run, genealogy, fab, window=(13, 18)):
    return window_population(s1_run[2], genealogy, window, fab.start_date, "Edge-Ring")


def test_exposure_matches_estimate_exposure(kit, s1_run, genealogy, fab, s1):
    out = kit.call("exposure", unit=s1.chamber, pattern="Edge-Ring", window=[13, 18])
    assert out == _roundtrip(out)
    ex = estimate_exposure(_population(s1_run, genealogy, fab), s1_run[2], genealogy, s1.chamber, "Edge-Ring",
                           fab.start_date)
    (row,) = out["exposures"]
    assert row["start"] == ex.start.isoformat() and row["end"] == ex.end.isoformat()
    assert row["method"] == ex.method
    assert row["selected_pass_days"] == (list(ex.selected) if ex.selected else None)
    assert row["chamber_runs"] == [list(r) for r in ex.runs]


@pytest.mark.parametrize("method", ["baseline", "exposure"])
def test_contain_matches_contain_finding(kit, s1_run, genealogy, fab, s1, method):
    out = kit.call("contain", unit=s1.chamber, pattern="Edge-Ring", window=[13, 18], method=method)
    c, _ = contain_finding(_population(s1_run, genealogy, fab), s1_run[2], genealogy, s1.chamber, "Edge-Ring",
                           fab.start_date, DEFAULT_BUFFER_HOURS, method)
    assert out["lots"] == list(c.lots) and out["n_lots"] == len(c.lots)
    assert out["per_chamber"][0]["hold_start"] == c.start.isoformat()
    assert out["buffer_hours"] == DEFAULT_BUFFER_HOURS


def test_contain_tool_unit_is_union_of_chambers(kit, s1_run, genealogy, fab):
    tool = "ETCH-03"
    out = kit.call("contain", unit=tool, pattern="Edge-Ring", window=[13, 18])
    pop = _population(s1_run, genealogy, fab)
    lots, done = set(), []
    for ch in sorted(genealogy.loc[genealogy["tool"] == tool, "chamber"].unique()):
        try:
            c, _ = contain_finding(pop, s1_run[2], genealogy, ch, "Edge-Ring", fab.start_date,
                                   DEFAULT_BUFFER_HOURS, "exposure")
        except ValueError:
            continue
        lots |= set(c.lots)
        done.append(ch)
    assert out["lots"] == sorted(lots)
    assert [r["chamber"] for r in out["per_chamber"]] == done
    assert len(done) + len(out["skipped"]) == 3


def test_trace_lot_matches_genealogy(kit, s1_run, genealogy):
    lot = genealogy["lot_id"].iloc[0]
    out = kit.call("trace_lot", lot_id=lot)
    assert out == _roundtrip(out)
    rows = genealogy[genealogy["lot_id"] == lot]
    assert out["wafers"] == rows["wafer_id"].nunique()
    assert {s["step"] for s in out["steps"]} == set(rows["step"])
    starts = [s["start"] for s in out["steps"]]
    assert starts == sorted(starts)
    for s in out["steps"]:
        g = rows[rows["step"] == s["step"]]
        assert s["chambers"] == g.groupby("chamber")["wafer_id"].nunique().to_dict()
    preds = s1_run[2][s1_run[2]["wafer_id"].isin(rows["wafer_id"])]
    assert sum(out["pred_counts"].values()) == len(preds)


@pytest.mark.parametrize("name,args,match", [
    ("trace_lot", {"lot_id": "L-NOPE"}, "이력에 없는 로트"),
    ("exposure", {"unit": "ETCH-09", "pattern": "Edge-Ring", "window": [13, 18]}, "이력에 없는 단위"),
    ("contain", {"unit": "ETCH-03/B", "pattern": "Edge-Ring", "window": [13, 18], "method": "magic"},
     "알 수 없는 격리 방법"),
])
def test_other_tools_reject_bad_args(kit, name, args, match):
    with pytest.raises(ValueError, match=match):
        kit.call(name, **args)


def test_tracer_line_count_matches_tool_calls(s1_run, genealogy, fab, tmp_path):
    from fabtrace.agent.tools import Toolkit
    from fabtrace.agent.trace import Tracer, read_trace

    path = tmp_path / "trace.jsonl"
    kit = Toolkit(s1_run[2], genealogy, fab.start_date, tracer=Tracer(path))
    out = kit.call("commonality", pattern="Edge-Ring", window=[13, 18], top_k=3)
    kit.call("contain", unit=out["ranking"][0]["unit"], pattern="Edge-Ring", window=[13, 18])
    kit.call("trace_lot", lot_id=genealogy["lot_id"].iloc[0])
    events = read_trace(path)
    assert len(events) == 3
    assert events[0]["summary"]["ranking"] == out["ranking"]


def test_one_trace_holds_tool_and_llm_calls(s1_run, genealogy, fab, tmp_path, monkeypatch):
    """도구와 LLM이 추적 기록 하나를 같이 쓰면 줄 수가 두 호출 수의 합이다 (#56 완료 기준)."""
    from fabtrace.agent.llm import Cassette, LLMClient, build_request, request_key
    from fabtrace.agent.tools import Toolkit
    from fabtrace.agent.trace import Tracer, read_trace

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    msgs = [{"role": "user", "content": "Edge-Ring 이상 구간을 조사하라"}]
    cassette = Cassette(tmp_path / "c.json")
    cassette.put(request_key(build_request("m", msgs)), build_request("m", msgs),
                 {"content": [{"type": "text", "text": "commonality를 부른다"}], "usage": {}})
    tracer = Tracer(tmp_path / "trace.jsonl")
    kit = Toolkit(s1_run[2], genealogy, fab.start_date, tracer=tracer)
    llm = LLMClient("replay", cassette, model="m", tracer=tracer)

    llm.create(msgs)
    kit.call("commonality", pattern="Edge-Ring", window=[13, 18])
    kit.call("commonality", pattern="Edge-Ring", window=[13, 18])
    llm.create(msgs)

    events = read_trace(tmp_path / "trace.jsonl")
    assert len(events) == tracer.count("tool") + tracer.count("llm") == 4
    assert [e["kind"] for e in events] == ["llm", "tool", "tool", "llm"]
