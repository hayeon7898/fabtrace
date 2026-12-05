import copy

import pytest

from fabtrace.agent.verify import (FIELD_MISMATCH, NOT_SIGNIFICANT, UNCITED_CAUSE, UNKNOWN_ID, UNSUPPORTED_NUMBER,
                                   extract_numbers, numeric_values, parse_number, supported, verify_report)


# ---------------------------------------------------------------------- 숫자 읽기와 비교
@pytest.mark.parametrize("written,actual,ok", [
    ("3.42", 3.4187, True),
    ("3.42", 3.4249, True),
    ("3.42", 3.4251, False),
    ("3.42", 3.52, False),
    ("0.05", 0.0499, True),
    ("0.050", 0.0499, True),
    ("0.050", 0.051, False),
    ("21", 21, True),
    ("21", 21.4, False),       # 정수 표기는 정확히 같아야 한다
    ("1.2e-05", 1.24e-5, True),
    ("1.2e-05", 1.3e-5, False),
])
def test_number_matches_by_written_digits(written, actual, ok):
    assert parse_number(written).matches(actual) is ok


@pytest.mark.parametrize("text,actual,ok", [
    ("q < 0.0001", 3e-7, True),
    ("q < 0.0001", 0.002, False),
    ("q ≤ 0.05", 0.05, True),
    ("0.05 미만", 0.03, True),
    ("0.05 미만", 0.07, False),
    ("lift >= 2", 3.4, True),
])
def test_inequalities(text, actual, ok):
    (n,) = extract_numbers(text)
    assert n.matches(actual) is ok


def test_identifiers_are_not_numbers():
    text = ("8D D4에서 ETCH-03/B(commonality:3f2a9c)가 S1의 원인이다. L-0001, 2026-01-13, CMP_02, top3, "
            "v2 모두 숫자가 아니다.")
    assert extract_numbers(text) == []


def test_numbers_in_korean_sentence():
    nums = extract_numbers("팹 아웃 13~18일, lift 3.42, q < 0.0001, 보류 로트 21개.")
    assert [(n.text, n.op) for n in nums] == [("13", None), ("18", None), ("3.42", None),
                                               ("< 0.0001", "<"), ("21", None)]


def test_nan_never_matches():
    assert not parse_number("1.0").matches(float("nan"))


def test_numeric_values_walks_output_and_counts_lists():
    out = {"window": [13, 18], "significant": ["ETCH-03/B", "ETCH-03/A"], "ok": True,
           "ranking": [{"lift": 3.4187, "q": 1e-6, "unit": "ETCH-03/B"}], "lots": ["L1"] * 21}
    values = numeric_values(out)
    assert {13.0, 18.0, 3.4187, 1e-6, 21.0, 2.0} <= set(values)
    assert values.count(1.0) == 1  # 랭킹 길이 1만 있다. True는 숫자로 세지 않는다
    assert supported(parse_number("3.42"), values) and not supported(parse_number("3.52"), values)


# ---------------------------------------------------------------------- 보고서 규칙

@pytest.fixture
def good(kit, s1):
    """S1 도구 결과로 만든 올바른 보고서와 저장소."""
    c = kit.call("commonality", pattern="Edge-Ring", window=[13, 18])
    row = next(r for r in c["ranking"] if r["unit"] == s1.chamber)
    k = kit.call("contain", unit=s1.chamber, pattern="Edge-Ring", window=[13, 18])
    report = {
        "summary": f"Edge-Ring 이상(팹 아웃 13~18일)의 원인은 {s1.chamber}다.",
        "causes": [{"unit": s1.chamber, "pattern": "Edge-Ring", "window": [13, 18],
                    "lift": row["lift"], "q": row["q"],
                    "statement": f"{s1.chamber}의 lift는 {row['lift']:.2f}, q < 0.001로 유의한 1위다.",
                    "cited": [c["result_id"]]}],
        "cause_undetermined": False,
        "containment": {"statement": f"보류 로트 {k['n_lots']}개를 유지한다.", "cited": [k["result_id"]]},
        "next_actions": [f"{s1.chamber} 점검"],
    }
    return report, kit.store, row


def _kinds(v):
    return [(x["kind"], x["where"]) for x in v.violations]


def test_correct_report_passes(good):
    report, store, _ = good
    v = verify_report(report, store)
    assert v.ok, v.violations
    assert v.cause_supported == [True] and v.counts()["fabricated_numbers"] == 0


def test_changed_number_in_statement_is_caught(good):
    report, store, row = good
    bad = copy.deepcopy(report)
    bad["causes"][0]["statement"] = bad["causes"][0]["statement"].replace(f"{row['lift']:.2f}",
                                                                          f"{row['lift'] + 0.3:.2f}")
    v = verify_report(bad, store)
    assert _kinds(v) == [(UNSUPPORTED_NUMBER, "causes[0]")]
    assert v.counts()["fabricated_numbers"] == 1 and v.cause_supported == [True]


@pytest.mark.parametrize("field,delta", [("lift", 0.3), ("q", 0.01)])
def test_changed_number_field_is_caught(good, field, delta):
    report, store, _ = good
    bad = copy.deepcopy(report)
    bad["causes"][0][field] = bad["causes"][0][field] + delta
    assert _kinds(verify_report(bad, store)) == [(FIELD_MISMATCH, f"causes[0].{field}")]


def test_changed_window_is_caught(good):
    report, store, _ = good
    bad = copy.deepcopy(report)
    bad["causes"][0]["window"] = [12, 18]
    assert (FIELD_MISMATCH, "causes[0].window") in _kinds(verify_report(bad, store))


def test_uncited_cause_is_caught(good):
    report, store, _ = good
    bad = copy.deepcopy(report)
    bad["causes"][0]["cited"] = []
    v = verify_report(bad, store)
    assert (UNCITED_CAUSE, "causes[0]") in _kinds(v)
    assert v.cause_supported == [False] and v.counts()["uncited_claims"] >= 1


def test_cause_citing_non_significant_result_is_caught(good, kit):
    report, store, _ = good
    c = kit.call("commonality", pattern="Edge-Ring", window=[13, 18])
    weak = next(r for r in c["ranking"] if not r["significant"])
    bad = copy.deepcopy(report)
    bad["causes"][0] |= {"unit": weak["unit"], "statement": "유의한 원인이다."}
    v = verify_report(bad, store)
    assert _kinds(v) == [(NOT_SIGNIFICANT, "causes[0]")] and v.cause_supported == [False]


def test_other_pattern_result_does_not_back_a_cause(good, kit):
    report, store, _ = good
    other = kit.call("commonality", pattern="Center", window=[13, 18])
    bad = copy.deepcopy(report)
    bad["causes"][0]["cited"] = [other["result_id"]]
    assert (UNCITED_CAUSE, "causes[0]") in _kinds(verify_report(bad, store))


def test_unknown_result_id_is_caught(good):
    report, store, _ = good
    bad = copy.deepcopy(report)
    bad["containment"]["cited"].append("contain:ffffff")
    assert _kinds(verify_report(bad, store)) == [(UNKNOWN_ID, "containment")]


def test_summary_numbers_need_citation_or_context(good):
    report, store, _ = good
    bad = copy.deepcopy(report)
    bad["summary"] += " 승인된 보류 로트는 987개다."
    assert _kinds(verify_report(bad, store)) == [(UNSUPPORTED_NUMBER, "summary")]
    assert verify_report(bad, store, context_values=[987]).ok  # 그래프가 아는 값이면 맞다
