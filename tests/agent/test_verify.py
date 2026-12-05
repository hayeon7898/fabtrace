import pytest

from fabtrace.agent.verify import extract_numbers, numeric_values, parse_number, supported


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
