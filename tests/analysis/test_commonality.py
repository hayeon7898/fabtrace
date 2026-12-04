import numpy as np
import pandas as pd
import pytest

from fabtrace.analysis.commonality import (analyze, chamber_table, exclude_passed, method_a, method_b, rank_of,
                                          unit_table)


def synthetic(seed: int, cause: str | None = "ET-02/B", n: int = 3000, base: float = 0.05, hit: float = 0.30):
    """공정 3단계. 마지막 단계는 모든 웨이퍼가 거치는 병목. cause를 거친 웨이퍼는 불량률이 hit."""
    rng = np.random.default_rng(seed)
    steps = {
        "DEP": ["DP-01/A", "DP-01/B", "DP-02/A", "DP-02/B"],
        "ETCH": ["ET-01/A", "ET-01/B", "ET-01/C", "ET-02/A", "ET-02/B", "ET-02/C"],
        "CLEAN": ["CL-01/A"],
    }
    rows, defects = [], {}
    for i in range(n):
        wid = f"W{i:05d}"
        passed = [rng.choice(chs) for chs in steps.values()]
        for (step, _), ch in zip(steps.items(), passed):
            rows.append({"wafer_id": wid, "step": step, "tool": ch.split("/")[0], "chamber": ch})
        p = hit if cause in passed else base
        defects[wid] = rng.random() < p
    gen = pd.DataFrame(rows)
    pop = pd.DataFrame({"wafer_id": list(defects), "day": 1, "is_defect": list(defects.values())})
    return gen, pop


def test_counts_are_consistent():
    gen, pop = synthetic(0)
    t = chamber_table(pop, gen)
    assert (t["passed"] + t["not_passed"] == len(pop)).all()
    assert (t["defect_passed"] + t["defect_not_passed"] == pop["is_defect"].sum()).all()


def test_method_a_falls_for_bottleneck_and_b_finds_cause():
    gen, pop = synthetic(1)
    t = chamber_table(pop, gen)
    assert method_a(t).iloc[0]["chamber"] == "CL-01/A"
    b = method_b(t)
    assert b.iloc[0]["chamber"] == "ET-02/B"
    assert b.iloc[0]["significant"]


def test_bottleneck_is_never_significant():
    gen, pop = synthetic(2)
    b = method_b(chamber_table(pop, gen))
    row = b[b["chamber"] == "CL-01/A"].iloc[0]
    assert row["p"] == 1.0 and not row["significant"]


def test_no_cause_few_significant():
    hits = 0
    for seed in range(20):
        gen, pop = synthetic(seed, cause=None)
        hits += int(method_b(chamber_table(pop, gen))["significant"].sum())
    assert hits <= 2  # 20개 데이터, 각 11개 챔버 검정 기준


def test_analyze_on_virtual_fab(genealogy, fab, s1):
    """가상 팹 이력에서 원인 챔버를 지난 웨이퍼의 예측 불량률만 올리면 방법 B가 찾는다."""
    rng = np.random.default_rng(0)
    wafers = genealogy[["wafer_id"]].drop_duplicates().reset_index(drop=True)
    lo, hi = s1.window(fab.start_date)
    etch = genealogy[(genealogy["chamber"] == s1.chamber) & genealogy["ts"].between(lo, hi, inclusive="left")]
    p = np.where(wafers["wafer_id"].isin(etch["wafer_id"]), 0.45, 0.054)
    wafers["pred_pattern"] = np.where(rng.random(len(wafers)) < p, "Edge-Ring", "none")

    res = analyze(wafers, genealogy, (13, 18), fab.start_date, "Edge-Ring")
    assert rank_of(res["B"], s1.chamber) == 1
    assert res["A"].iloc[0]["chamber"] == "CLN-01/A"

STEPS = {
    "DEP": ["DP-01/A", "DP-01/B", "DP-02/A", "DP-02/B"],
    "ETCH": ["ET-01/A", "ET-01/B", "ET-01/C", "ET-02/A", "ET-02/B", "ET-02/C"],
    "CLEAN": ["CL-01/A"],
}


def synthetic_multi(seed: int, hits: dict[str, float], n: int = 3000, base: float = 0.05):
    """hits의 단위(챔버나 설비)를 지난 웨이퍼는 그 불량률을 따른다. 여럿을 지나면 큰 값."""
    rng = np.random.default_rng(seed)
    rows, defects = [], {}
    for i in range(n):
        wid = f"W{i:05d}"
        p = base
        for step, chs in STEPS.items():
            ch = rng.choice(chs)
            tool = ch.split("/")[0]
            rows.append({"wafer_id": wid, "step": step, "tool": tool, "chamber": ch})
            p = max(p, hits.get(ch, base), hits.get(tool, base))
        defects[wid] = rng.random() < p
    gen = pd.DataFrame(rows)
    pop = pd.DataFrame({"wafer_id": list(defects), "day": 1, "is_defect": list(defects.values())})
    return gen, pop


def test_chamber_unit_table_matches_chamber_table():
    gen, pop = synthetic(3)
    t = unit_table(pop, gen, "chamber")
    pd.testing.assert_frame_equal(t.drop(columns="unit"), chamber_table(pop, gen))
    assert (t["unit"] == t["chamber"]).all()


def test_tool_unit_counts_are_consistent():
    gen, pop = synthetic(4)
    t = unit_table(pop, gen, "tool")
    assert "chamber" not in t.columns
    assert set(t["unit"]) == {"DP-01", "DP-02", "ET-01", "ET-02", "CL-01"}
    assert (t["passed"] + t["not_passed"] == len(pop)).all()
    assert (t["defect_passed"] + t["defect_not_passed"] == pop["is_defect"].sum()).all()


def test_tool_unit_finds_tool_wide_cause():
    """설비 전체가 원인이면 설비 단위에서 1위로 유의하다."""
    gen, pop = synthetic_multi(5, {"ET-02": 0.15})
    b = method_b(unit_table(pop, gen, "tool"))
    assert b.iloc[0]["unit"] == "ET-02" and b.iloc[0]["significant"]
    assert rank_of(b, "ET-02") == 1


def test_exclude_reveals_second_cause():
    """강한 원인을 빼면 가려졌던 약한 원인이 1위로 올라온다."""
    gen, pop = synthetic_multi(6, {"ET-02/B": 0.45, "DP-01/A": 0.12})
    before = method_b(chamber_table(pop, gen))
    assert before.iloc[0]["chamber"] == "ET-02/B"

    kept = exclude_passed(pop, gen, ["ET-02/B"])
    passed_b = gen.loc[gen["chamber"] == "ET-02/B", "wafer_id"]
    assert not kept["wafer_id"].isin(passed_b).any()
    after = method_b(chamber_table(kept, gen))
    assert after.iloc[0]["chamber"] == "DP-01/A" and after.iloc[0]["significant"]


def test_exclude_accepts_tool_and_rejects_unknown():
    gen, pop = synthetic(7)
    kept = exclude_passed(pop, gen, ["ET-02"])
    assert not kept["wafer_id"].isin(gen.loc[gen["tool"] == "ET-02", "wafer_id"]).any()
    assert exclude_passed(pop, gen, []) is pop
    with pytest.raises(ValueError, match="이력에 없는 단위"):
        exclude_passed(pop, gen, ["ET-09/A"])


def test_unknown_unit_raises():
    gen, pop = synthetic(8)
    with pytest.raises(ValueError, match="알 수 없는 단위"):
        unit_table(pop, gen, "lot")
