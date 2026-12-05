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


# ---------------------------------------------------------------------- 보고서 규칙
ALPHA = 0.05

# 위반 종류. E7 지표: 지어낸 숫자 = FABRICATED, 인용 없는 주장 = UNCITED
UNKNOWN_ID = "unknown_id"              # 저장소에 없는 결과 ID를 인용
UNCITED_CAUSE = "uncited_cause"        # 원인이 같은 패턴의 공통성 분석 결과를 인용하지 않음
NOT_SIGNIFICANT = "not_significant"    # 인용한 공통성 분석에서 그 단위가 q < 0.05가 아님
FIELD_MISMATCH = "field_mismatch"      # 원인의 lift, q, window가 인용한 결과와 다름
UNSUPPORTED_NUMBER = "unsupported_number"  # 문장 속 숫자가 인용한 결과에 없음
FABRICATED = (FIELD_MISMATCH, UNSUPPORTED_NUMBER)
UNCITED = (UNCITED_CAUSE, NOT_SIGNIFICANT, UNKNOWN_ID)


@dataclass
class Verification:
    violations: list[dict]
    cause_supported: list[bool]   # 원인마다 인용 규칙을 지켰는지. 지키지 않은 원인은 하네스가 내린다

    @property
    def ok(self) -> bool:
        return not self.violations

    def counts(self) -> dict:
        by_kind: dict[str, int] = {}
        for v in self.violations:
            by_kind[v["kind"]] = by_kind.get(v["kind"], 0) + 1
        return by_kind | {"fabricated_numbers": sum(by_kind.get(k, 0) for k in FABRICATED),
                          "uncited_claims": sum(by_kind.get(k, 0) for k in UNCITED)}

    def to_dict(self) -> dict:
        return {"ok": self.ok, "violations": self.violations, "cause_supported": self.cause_supported,
                "counts": self.counts()}


def verify_report(report: dict, store, context_values: list[float] = ()) -> Verification:
    """보고서를 결과 저장소(ResultStore)의 도구 출력과 대조한다.

    - 원인: 같은 패턴의 공통성 분석 결과 중 그 단위가 q < 0.05인 것을 인용해야 한다. lift, q는 그 결과의
      그 단위 값, window는 그 결과의 구간과 맞아야 한다. 문장 속 숫자는 그 원인이 인용한 결과에 있어야 한다.
    - 요약, 보류 서술, 다음 행동: 문장 속 숫자는 보고서 전체가 인용한 결과나 context_values(승인, 최종
      보류 로트 수처럼 그래프가 아는 값)에 있어야 한다.
    """
    violations: list[dict] = []
    all_cited: list[str] = []

    def known(rids: list[str], where: str) -> list:
        out = []
        for rid in dict.fromkeys(rids or []):
            all_cited.append(rid)
            if rid in store:
                out.append(store.get(rid))
            else:
                violations.append({"kind": UNKNOWN_ID, "where": where, "detail": rid})
        return out

    def check_text(text: str, values: list[float], where: str) -> None:
        for n in extract_numbers(text):
            if not supported(n, values):
                violations.append({"kind": UNSUPPORTED_NUMBER, "where": where, "detail": n.text})

    cause_supported = []
    for i, cause in enumerate(report.get("causes") or []):
        where = f"causes[{i}]"
        results = known(cause.get("cited"), where)
        same = [r for r in results if r.tool == "commonality" and r.args.get("pattern") == cause.get("pattern")]
        backing = next((r for r in same if cause.get("unit") in r.summary.get("significant", [])), None)
        if not same:
            violations.append({"kind": UNCITED_CAUSE, "where": where,
                               "detail": f"{cause.get('unit')}: {cause.get('pattern')} 공통성 분석 결과를 인용하지 않음"})
        elif backing is None:
            violations.append({"kind": NOT_SIGNIFICANT, "where": where,
                               "detail": f"{cause.get('unit')}: 인용한 공통성 분석에서 q < {ALPHA}가 아님"})
        cause_supported.append(backing is not None)
        if backing is not None:
            violations += _check_fields(cause, backing, where)
        values = [v for r in results for v in numeric_values(r.summary)]
        check_text(cause.get("statement", ""), values, where)

    containment = report.get("containment") or {}
    known(containment.get("cited"), "containment")
    pool = [v for rid in dict.fromkeys(all_cited) if rid in store
            for v in numeric_values(store.get(rid).summary)] + [float(v) for v in context_values]
    check_text(report.get("summary", ""), pool, "summary")
    check_text(containment.get("statement", ""), pool, "containment")
    for j, action in enumerate(report.get("next_actions") or []):
        check_text(action, pool, f"next_actions[{j}]")
    return Verification(violations, cause_supported)


def _check_fields(cause: dict, result, where: str) -> list[dict]:
    """원인의 숫자 필드를 인용한 공통성 분석의 그 단위 값과 대조한다. 값은 저장소의 원래 출력에서 읽는다."""
    b = result.raw["B"]
    name = b["chamber"] if result.args.get("unit", "chamber") == "chamber" else b["unit"]
    row = b[name == cause["unit"]].iloc[0]
    out = []
    for field in ("lift", "q"):
        written = cause.get(field)
        if written is None or not parse_number(repr(float(written))).matches(float(row[field])):
            out.append({"kind": FIELD_MISMATCH, "where": f"{where}.{field}",
                        "detail": f"{written} (도구 출력 {float(row[field]):.4g})"})
    if list(cause.get("window") or []) != list(result.args["window"]):
        out.append({"kind": FIELD_MISMATCH, "where": f"{where}.window",
                    "detail": f"{cause.get('window')} (도구 출력 {result.args['window']})"})
    return out
