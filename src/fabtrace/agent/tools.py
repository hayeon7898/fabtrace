"""에이전트 도구 계층: 분석 함수를 JSON 인자로 부를 수 있게 감싼다 (스펙 06 범위 A).

- 에이전트는 계산하지 않는다. 통계는 analysis 함수가 하고, 이 모듈은 인자를 받아 그 함수를 부르고
  결과를 요약할 뿐이다. LangGraph에 의존하지 않는 순수 파이썬으로 두어 그래프와 MCP 서버가 함께 쓴다.
- Toolkit: 팹 하나의 예측과 공정 이력을 묶는다. 도구는 JSON으로 직렬화할 수 있는 인자만 받는다.
  예측은 pred_pattern 컬럼만 들여온다. 정답은 받지 않는다.
- 결과 ID: 도구 이름과 기본값을 채운 인자로 정한다(예: commonality:3f2a9c). 같은 Toolkit에서 같은
  입력이면 같은 ID이고, 다시 부르면 저장된 결과를 돌려준다. 보고서의 주장은 이 ID를 인용한다.
- 요약과 원래 값: 에이전트에게는 요약(summary)만 돌려준다. 원래 값(raw)은 결과 저장소에 두고, 검증
  노드가 결과 ID로 꺼내 보고서 숫자를 대조한다. 요약의 숫자는 반올림하지 않는다.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from fabtrace.analysis.containment import DEFAULT_BUFFER_HOURS
from fabtrace.analysis.spc import PRED_COL

ID_HEX = 6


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

    TOOLS: tuple[str, ...] = ()

    def __init__(self, predictions: pd.DataFrame, genealogy: pd.DataFrame, start_date: str,
                 buffer_hours: float = DEFAULT_BUFFER_HOURS, store: ResultStore | None = None):
        if PRED_COL not in predictions.columns:
            raise ValueError(f"예측 컬럼 {PRED_COL}이 없음. 도구는 분류기 예측만 입력으로 받는다.")
        self.predictions = predictions[["wafer_id", PRED_COL]]  # 예측 외의 컬럼은 들여오지 않는다
        self.genealogy = genealogy
        self.start_date = start_date
        self.buffer_hours = buffer_hours
        self.store = store if store is not None else ResultStore()

    def call(self, name: str, **args) -> dict:
        if name not in self.TOOLS:
            raise ValueError(f"알 수 없는 도구 {name!r}. 가능한 값: {', '.join(self.TOOLS)}")
        return getattr(self, name)(**args)

    def _run(self, tool: str, args: dict, compute) -> dict:
        """args는 기본값을 채운 인자. compute()는 (raw, summary)를 돌려준다."""
        rid = result_id(tool, args)
        if rid not in self.store:
            raw, summary = compute()
            self.store.put(ToolResult(rid, tool, args, to_jsonable(summary), raw))
        return self.store.get(rid).to_json()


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
