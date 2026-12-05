"""에이전트 도구 계층: 분석 함수를 JSON 인자로 부를 수 있게 감싼다 (스펙 06 범위 A).

- 에이전트는 계산하지 않는다. 통계는 analysis 함수가 하고, 이 모듈은 인자를 받아 그 함수를 부르고
  결과를 요약할 뿐이다. LangGraph에 의존하지 않는 순수 파이썬으로 두어 그래프와 MCP 서버가 함께 쓴다.
- Toolkit: 팹 하나의 예측과 공정 이력을 묶는다. 도구는 JSON으로 직렬화할 수 있는 인자만 받는다.
  예측은 pred_pattern 컬럼만 들여온다. 정답은 받지 않는다.
- 결과 ID: 도구 이름과 기본값을 채운 인자로 정한다(예: commonality:3f2a9c). 같은 Toolkit에서 같은
  입력이면 같은 ID이고, 다시 부르면 저장된 결과를 돌려준다. 보고서의 주장은 이 ID를 인용한다.
- 설비 단위: exposure와 contain은 챔버 기준 함수만 있으므로, 설비를 받으면 그 설비의 챔버마다 구해
  보류 로트를 합친다. 구간 웨이퍼가 지나지 않은 챔버는 기준 노출 기간이 없어 건너뛰고 skipped에 남긴다.
- 요약과 원래 값: 에이전트에게는 요약(summary)만 돌려준다. 원래 값(raw)은 결과 저장소에 두고, 검증
  노드가 결과 ID로 꺼내 보고서 숫자를 대조한다. 요약의 숫자는 반올림하지 않는다.
- 추적: tracer를 주면 call()을 거친 호출을 모두 기록한다. 인자 오류로 실패한 호출도 남긴다. 에이전트가
  도구를 잘못 부르는 것도 E7에서 볼 지표이기 때문이다. 그래프와 MCP 서버는 call()로만 부른다.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from fabtrace.agent.trace import Tracer
from fabtrace.analysis import chamber_monitor
from fabtrace.analysis.commonality import UNITS, analyze, window_population
from fabtrace.analysis.containment import DEFAULT_BUFFER_HOURS
from fabtrace.analysis.exposure import estimate_exposure
from fabtrace.analysis.pipeline import DEFECT_PATTERNS, contain_finding
from fabtrace.analysis.spc import PRED_COL, detect, fab_out_days

ID_HEX = 6
DEFAULT_TOP_K = 10
CONTAIN_METHODS = ("baseline", "exposure")


def canonical_args(args: dict) -> str:
    """인자를 키 순서와 공백에 상관없는 문자열로 만든다. 튜플은 리스트로 본다."""
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def result_id(tool: str, args: dict) -> str:
    digest = hashlib.sha256(f"{tool}|{canonical_args(args)}".encode()).hexdigest()
    return f"{tool}:{digest[:ID_HEX]}"


@dataclass
class ToolResult:
    id: str
    tool: str
    args: dict
    summary: dict   # 에이전트에게 주는 JSON
    raw: Any        # 분석 함수의 원래 출력

    def to_json(self) -> dict:
        return {"result_id": self.id, **self.summary}


@dataclass
class ResultStore:
    """결과 ID -> ToolResult. 검증 노드가 인용된 ID로 원래 값을 꺼낸다."""
    items: dict[str, ToolResult] = field(default_factory=dict)

    def put(self, r: ToolResult) -> ToolResult:
        old = self.items.get(r.id)
        if old is not None and (old.tool, canonical_args(old.args)) != (r.tool, canonical_args(r.args)):
            raise RuntimeError(f"결과 ID 충돌: {r.id}")
        self.items[r.id] = r
        return r

    def get(self, rid: str) -> ToolResult:
        if rid not in self.items:
            raise KeyError(f"없는 결과 ID {rid}")
        return self.items[rid]

    def __contains__(self, rid: str) -> bool:
        return rid in self.items

    def __len__(self) -> int:
        return len(self.items)


class Toolkit:
    """팹 하나에 묶인 도구 모음. call(name, **args)은 JSON dict를 돌려준다."""

    TOOLS: tuple[str, ...] = ("monitor", "commonality", "exposure", "contain", "trace_lot")

    def __init__(self, predictions: pd.DataFrame, genealogy: pd.DataFrame, start_date: str,
                 buffer_hours: float = DEFAULT_BUFFER_HOURS, store: ResultStore | None = None,
                 tracer: Tracer | None = None):
        if PRED_COL not in predictions.columns:
            raise ValueError(f"예측 컬럼 {PRED_COL}이 없음. 도구는 분류기 예측만 입력으로 받는다.")
        self.predictions = predictions[["wafer_id", PRED_COL]]  # 예측 외의 컬럼은 들여오지 않는다
        self.genealogy = genealogy
        self.start_date = start_date
        self.buffer_hours = buffer_hours
        self.store = store if store is not None else ResultStore()
        self.tracer = tracer
        self._cached = False

    def call(self, name: str, **args) -> dict:
        start = time.perf_counter()
        self._cached = False
        try:
            if name not in self.TOOLS:
                raise ValueError(f"알 수 없는 도구 {name!r}. 가능한 값: {', '.join(self.TOOLS)}")
            out = getattr(self, name)(**args)
        except Exception as e:
            if self.tracer is not None:
                self.tracer.tool(name, to_jsonable(args), error=f"{type(e).__name__}: {e}",
                                 elapsed_s=time.perf_counter() - start)
            raise
        if self.tracer is not None:
            summary = {k: v for k, v in out.items() if k != "result_id"}
            self.tracer.tool(name, to_jsonable(args), result_id=out["result_id"], summary=summary,
                             cached=self._cached, elapsed_s=time.perf_counter() - start)
        return out

    # ------------------------------------------------------------------ 도구
    def monitor(self, patterns: list[str] | None = None, chamber: bool = False) -> dict:
        """공장 전체 p 관리도의 이상 구간. chamber=True이면 챔버 감시 알림도 붙인다.

        챔버 감시의 중심선은 파이프라인과 같이 공장 전체 관리도의 중심선을 쓴다. 알림은 거르지 않고
        모두 돌려준다. 알린 날 수(alarm_days)로 확인할지는 에이전트가 정한다.
        """
        patterns = _patterns(patterns)
        args = {"patterns": patterns, "chamber": bool(chamber)}

        def compute():
            charts, windows, excursions = {}, {}, []
            for p in patterns:
                chart, ws = detect(self.predictions, self.genealogy, p, self.start_date)
                charts[p], windows[p] = chart, ws
                for s, e in ws:
                    span = chart.loc[s:e]
                    excursions.append({"pattern": p, "window": [s, e], "center": chart["center"].iloc[0],
                                       "wafers": span["n"].sum(), "defects": span["defects"].sum(),
                                       "max_p": span["p"].max()})
            raw = {"charts": charts, "windows": windows}
            summary = {"patterns": patterns, "excursions": excursions}
            if chamber:
                centers = {p: float(charts[p]["center"].iloc[0]) for p in patterns}
                cm = chamber_monitor.monitor(self.predictions, self.genealogy, self.start_date, patterns,
                                             centers=centers)
                aw = chamber_monitor.alarm_windows(cm.alarms, self.genealogy, self.start_date)
                raw |= {"chamber_monitor": cm, "alarm_windows": aw}
                summary["chamber_alarms"] = [
                    {"pattern": a["pattern"], "step": a["step"], "chamber": a["chamber"],
                     "pass_days": [a["start_day"], a["end_day"]], "alarm_days": a["alarm_days"],
                     "fab_out_window": [a["fab_out_start"], a["fab_out_end"]], "max_p": a["max_p"],
                     "center": a["center"]}
                    for a in aw.to_dict("records")]
                summary["min_alarm_days"] = chamber_monitor.MIN_ALARM_DAYS
            return raw, summary

        return self._run("monitor", args, compute)

    def commonality(self, pattern: str, window: list[int], unit: str = "chamber",
                    exclude: list[str] | None = None, top_k: int = DEFAULT_TOP_K) -> dict:
        """window(팹 아웃 날짜, 양 끝 포함)의 공통성 분석 방법 B. 순위는 상위 top_k개만 돌려준다.

        unit은 chamber 또는 tool. exclude의 챔버나 설비를 지난 웨이퍼는 구간에서 뺀다.
        """
        _patterns([pattern])
        if unit not in UNITS:
            raise ValueError(f"알 수 없는 단위 {unit!r}. 가능한 값: {', '.join(UNITS)}")
        args = {"pattern": pattern, "window": _window(window), "unit": unit,
                "exclude": sorted(set(exclude or [])), "top_k": int(top_k)}

        def compute():
            res = analyze(self.predictions, self.genealogy, tuple(args["window"]), self.start_date, pattern,
                          unit=unit, exclude=args["exclude"])
            b, pop = res["B"], res["population"]
            name = b["chamber"] if unit == "chamber" else b["unit"]
            ranking = [{"rank": r["rank"], "unit": n, "step": r["step"], "passed": r["passed"],
                        "defect_passed": r["defect_passed"], "defect_rate": r["defect_rate"],
                        "lift": r["lift"], "p": r["p"], "q": r["q"], "significant": r["significant"]}
                       for n, r in zip(name.head(top_k), b.head(top_k).to_dict("records"))]
            summary = {"pattern": pattern, "window": args["window"], "unit": unit, "exclude": args["exclude"],
                       "population": len(pop), "defects": pop["is_defect"].sum(),
                       "defect_rate": pop["is_defect"].mean() if len(pop) else 0.0,
                       "significant": name[b["significant"]].tolist(), "units_tested": len(b),
                       "ranking": ranking}
            return res, summary

        return self._run("commonality", args, compute)

    def exposure(self, unit: str, pattern: str, window: list[int]) -> dict:
        """원인 후보(챔버나 설비)의 노출 기간. 여유 시간은 더하지 않는다 (exposure.estimate_exposure).

        window는 원인을 찾은 공통성 분석 구간(팹 아웃 날짜)이다. 그 구간 웨이퍼가 챔버를 지난 시각이
        기준 노출 기간이고, 챔버 자신의 통과 날짜별 관리도로 넓힌다.
        """
        _patterns([pattern])
        chambers = self._chambers_of(unit)
        args = {"unit": unit, "pattern": pattern, "window": _window(window)}

        def compute():
            pop = self._population(pattern, args["window"])
            raw, rows, skipped = {}, [], []
            for ch in chambers:
                try:
                    ex = estimate_exposure(pop, self.predictions, self.genealogy, ch, pattern, self.start_date)
                except ValueError as e:
                    skipped.append({"chamber": ch, "reason": str(e)})
                    continue
                raw[ch] = ex
                rows.append({"chamber": ch, "method": ex.method, "anchor": list(ex.anchor),
                             "chamber_runs": [list(r) for r in ex.runs],
                             "selected_pass_days": list(ex.selected) if ex.selected else None,
                             "start": ex.start, "end": ex.end})
            return raw, {"unit": unit, "pattern": pattern, "window": args["window"],
                         "exposures": rows, "skipped": skipped}

        return self._run("exposure", args, compute)

    def contain(self, unit: str, pattern: str, window: list[int], method: str = "exposure",
                buffer_hours: float | None = None) -> dict:
        """원인 후보(챔버나 설비)의 출하 보류 로트 (pipeline.contain_finding).

        method: baseline은 구간 웨이퍼가 지난 시각, exposure는 챔버 관리도로 다시 잡은 노출 기간을 쓴다.
        hold_start, hold_end는 여유 시간을 더한 추적 기간이다.
        """
        _patterns([pattern])
        if method not in CONTAIN_METHODS:
            raise ValueError(f"알 수 없는 격리 방법 {method!r}. 가능한 값: {', '.join(CONTAIN_METHODS)}")
        chambers = self._chambers_of(unit)
        buffer = float(self.buffer_hours if buffer_hours is None else buffer_hours)
        args = {"unit": unit, "pattern": pattern, "window": _window(window), "method": method,
                "buffer_hours": buffer}

        def compute():
            pop = self._population(pattern, args["window"])
            raw, rows, skipped, lots = {}, [], [], set()
            for ch in chambers:
                try:
                    c, ex = contain_finding(pop, self.predictions, self.genealogy, ch, pattern, self.start_date,
                                            buffer, method)
                except ValueError as e:
                    skipped.append({"chamber": ch, "reason": str(e)})
                    continue
                raw[ch] = (c, ex)
                lots |= set(c.lots)
                rows.append({"chamber": ch, "hold_start": c.start, "hold_end": c.end,
                             "lots": len(c.lots), "wafers": len(c.wafers)})
            return raw, {"unit": unit, "pattern": pattern, "window": args["window"], "method": method,
                         "buffer_hours": buffer, "n_lots": len(lots), "lots": sorted(lots),
                         "per_chamber": rows, "skipped": skipped}

        return self._run("contain", args, compute)

    def trace_lot(self, lot_id: str) -> dict:
        """로트 하나의 공정 이력(단계 순서대로)과 예측 패턴별 웨이퍼 수."""
        rows = self.genealogy[self.genealogy["lot_id"] == lot_id]
        if rows.empty:
            raise ValueError(f"이력에 없는 로트 {lot_id!r}")
        args = {"lot_id": lot_id}

        def compute():
            steps = []
            for step, g in sorted(rows.groupby("step"), key=lambda kv: kv[1]["ts"].min()):
                steps.append({"step": step, "tools": sorted(g["tool"].unique()),
                              "chambers": g.groupby("chamber")["wafer_id"].nunique().to_dict(),
                              "start": g["ts"].min(), "end": g["ts"].max()})
            wafer_ids = rows["wafer_id"].unique()
            preds = self.predictions[self.predictions["wafer_id"].isin(wafer_ids)]
            out_days = fab_out_days(rows, self.start_date)
            return rows, {"lot_id": lot_id, "wafers": len(wafer_ids), "steps": steps,
                          "fab_out_days": [out_days.min(), out_days.max()],
                          "pred_counts": preds[PRED_COL].value_counts().sort_index().to_dict()}

        return self._run("trace_lot", args, compute)

    # ------------------------------------------------------------------ 내부
    def _chambers_of(self, unit: str) -> list[str]:
        """챔버 이름이면 그 챔버, 설비 이름이면 그 설비의 챔버들."""
        g = self.genealogy
        if (g["chamber"] == unit).any():
            return [unit]
        chambers = sorted(g.loc[g["tool"] == unit, "chamber"].unique())
        if not chambers:
            raise ValueError(f"이력에 없는 단위 {unit!r}")
        return chambers

    def _population(self, pattern: str, window: list[int]):
        return window_population(self.predictions, self.genealogy, tuple(window), self.start_date, pattern)

    def _run(self, tool: str, args: dict, compute) -> dict:
        """args는 기본값을 채운 인자. compute()는 (raw, summary)를 돌려준다."""
        rid = result_id(tool, args)
        self._cached = rid in self.store
        if not self._cached:
            raw, summary = compute()
            self.store.put(ToolResult(rid, tool, args, to_jsonable(summary), raw))
        return self.store.get(rid).to_json()


_WINDOW = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
           "description": "팹 아웃 날짜 구간 [시작, 끝], 양 끝 포함"}
_PATTERN = {"type": "string", "enum": list(DEFECT_PATTERNS), "description": "불량 패턴"}
_UNIT_NAME = {"type": "string", "description": "챔버(예: ETCH-03/B) 또는 설비(예: ETCH-03) 이름"}

# Anthropic API 도구 정의. 인자 이름과 기본값은 Toolkit 메서드와 같아야 한다 (tests/agent/test_graph.py).
TOOL_SPECS: list[dict] = [
    {"name": "monitor",
     "description": "공장 전체 p 관리도의 이상 구간을 패턴별로 찾는다. chamber=true이면 챔버별 감시 알림도 붙인다. "
                    "알림은 거르지 않으므로 alarm_days가 min_alarm_days 이상인지 직접 본다.",
     "input_schema": {"type": "object", "properties": {
         "patterns": {"type": "array", "items": _PATTERN, "description": "볼 패턴. 없으면 전부"},
         "chamber": {"type": "boolean", "description": "챔버 감시 알림을 붙일지. 기본 false"}}}},
    {"name": "commonality",
     "description": "구간의 불량 웨이퍼가 공통으로 거친 단위를 찾는다(lift, Fisher 검정, BH 보정). q < 0.05가 유의하다. "
                    "unit=tool이면 설비 단위로 본다. exclude의 챔버나 설비를 지난 웨이퍼를 빼고 다시 보면 "
                    "첫 원인에 가려진 두 번째 원인을 찾을 수 있다.",
     "input_schema": {"type": "object", "properties": {
         "pattern": _PATTERN, "window": _WINDOW,
         "unit": {"type": "string", "enum": list(UNITS), "description": "분석 단위. 기본 chamber"},
         "exclude": {"type": "array", "items": _UNIT_NAME, "description": "뺄 챔버나 설비"},
         "top_k": {"type": "integer", "minimum": 1, "description": f"돌려줄 순위 수. 기본 {DEFAULT_TOP_K}"}},
         "required": ["pattern", "window"]}},
    {"name": "exposure",
     "description": "원인 후보의 노출 기간을 추정한다. 설비를 주면 그 설비의 챔버마다 구한다. 여유 시간은 더하지 않는다.",
     "input_schema": {"type": "object", "properties": {"unit": _UNIT_NAME, "pattern": _PATTERN, "window": _WINDOW},
                      "required": ["unit", "pattern", "window"]}},
    {"name": "contain",
     "description": "원인 후보를 지난 로트 중 출하를 보류할 로트를 구한다. 설비를 주면 챔버마다 구해 합친다.",
     "input_schema": {"type": "object", "properties": {
         "unit": _UNIT_NAME, "pattern": _PATTERN, "window": _WINDOW,
         "method": {"type": "string", "enum": list(CONTAIN_METHODS),
                    "description": "baseline은 구간 웨이퍼가 지난 시각, exposure는 챔버 관리도로 다시 잡은 노출 기간. 기본 exposure"},
         "buffer_hours": {"type": "number", "minimum": 0, "description": "노출 기간 앞뒤 여유 시간. 기본 24"}},
         "required": ["unit", "pattern", "window"]}},
    {"name": "trace_lot",
     "description": "로트 하나의 단계별 설비, 챔버, 시각과 예측 패턴별 웨이퍼 수를 본다.",
     "input_schema": {"type": "object", "properties": {"lot_id": {"type": "string"}}, "required": ["lot_id"]}},
]


def _patterns(patterns: list[str] | None) -> list[str]:
    if patterns is None:
        return list(DEFECT_PATTERNS)
    unknown = [p for p in patterns if p not in DEFECT_PATTERNS]
    if unknown:
        raise ValueError(f"알 수 없는 패턴 {unknown}. 가능한 값: {', '.join(DEFECT_PATTERNS)}")
    return list(patterns)


def _window(window) -> list[int]:
    s, e = (int(d) for d in window)
    if s > e:
        raise ValueError(f"구간 시작 {s}이 끝 {e}보다 늦음")
    return [s, e]


def to_jsonable(x):
    """numpy와 pandas 값을 JSON 기본 타입으로 바꾼다."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        return x.item()
    return x
