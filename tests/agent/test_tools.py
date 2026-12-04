"""도구 출력이 같은 입력의 analysis 함수 결과와 같은가 (스펙 06 완료 기준 1)."""

import json

import pytest

from fabtrace.analysis import chamber_monitor
from fabtrace.analysis.commonality import analyze
from fabtrace.analysis.pipeline import DEFECT_PATTERNS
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
