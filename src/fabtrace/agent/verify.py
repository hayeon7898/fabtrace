"""보고서 검증: 숫자와 인용을 도구 출력과 대조한다 (스펙 06 범위 B 하네스).

숫자 대조
- 보고서의 숫자는 두 곳에 있다. 원인의 숫자 필드(lift, q)는 인용한 공통성 분석 결과의 그 단위 값과
  엄격히 대조한다. 문장 속 숫자는 인용한 결과 어딘가에 있는 값인지 확인한다. 하네스 없는 에이전트가
  지어내는 숫자는 대개 문장 속에 있어서, E7의 "지어낸 숫자 수"를 세려면 문장까지 봐야 한다.
- 맞다고 보는 기준은 적은 자릿수다. 3.42는 3.415 이상 3.425 이하인 값과 맞는다. 상대 오차로 보면 0.0499와
  0.051처럼 유의성 판단이 갈리는 값을 놓친다. 정수는 정확히 같아야 한다.
- 부등호 표기(q < 0.0001, 0.05 미만)는 실제 값이 그 조건을 만족하면 맞다.
- 문장에서는 영문자, 숫자, 하이픈, 슬래시, 콜론, 밑줄에 붙은 숫자를 세지 않는다. 챔버 이름(ETCH-03/B),
  결과 ID(commonality:3f2a9c), 로트 ID(L-0001), 8D, D4, S1, ISO 날짜 같은 식별자 속 숫자다.
"""

import math
import re
from dataclasses import dataclass
from decimal import Decimal

_OPS = {"<": "<", "<=": "<=", "≤": "<=", ">": ">", ">=": ">=", "≥": ">="}
_WORD_OPS = {"미만": "<", "이하": "<=", "초과": ">", "이상": ">="}
_ID_CHARS = r"A-Za-z0-9_\-/:"
NUMBER_RE = re.compile(
    rf"(?<![{_ID_CHARS}.])"                     # 식별자나 소수의 일부가 아니다
    r"(?P<op>(?:<=|>=|[<>≤≥])\s*)?"
    r"(?P<num>\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    rf"(?![{_ID_CHARS}])"
    r"(?P<word>\s*(?:미만|이하|초과|이상))?"
)


@dataclass(frozen=True)
class Number:
    text: str          # 보고서에 적힌 그대로 (예: "3.42", "< 0.0001")
    value: float
    op: str | None     # <, <=, >, >= 또는 None
    half_width: float  # 적은 자릿수의 반 단위. 3.42면 0.005, 21이면 0.5

    def matches(self, actual: float) -> bool:
        if actual is None or (isinstance(actual, float) and math.isnan(actual)):
            return False
        if self.op == "<":
            return actual < self.value
        if self.op == "<=":
            return actual <= self.value
        if self.op == ">":
            return actual > self.value
        if self.op == ">=":
            return actual >= self.value
        if self.half_width >= 0.5:  # 정수 표기는 정확히 같아야 한다
            return float(actual) == self.value
        return abs(actual - self.value) <= self.half_width * (1 + 1e-9)


def parse_number(num: str, op: str | None = None) -> Number:
    exponent = Decimal(num).as_tuple().exponent
    half = 0.5 * 10.0 ** exponent
    return Number(text=(f"{op} {num}" if op else num), value=float(num), op=op, half_width=half)


def extract_numbers(text: str) -> list[Number]:
    """문장 속 숫자. 식별자 속 숫자는 빼고, 앞의 부등호나 뒤의 미만, 이하, 초과, 이상을 함께 읽는다."""
    out = []
    for m in NUMBER_RE.finditer(text or ""):
        op = _OPS.get((m.group("op") or "").strip()) or _WORD_OPS.get((m.group("word") or "").strip())
        out.append(parse_number(m.group("num"), op))
    return out


def numeric_values(obj) -> list[float]:
    """도구 출력에 있는 숫자 전부. 목록의 길이도 넣는다(예: 유의한 챔버 2개, 보류 로트 21개)."""
    out: list[float] = []

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            out.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            out.append(float(len(x)))
            for v in x:
                walk(v)
    walk(obj)
    return out


def supported(number: Number, values: list[float]) -> bool:
    return any(number.matches(v) for v in values)
