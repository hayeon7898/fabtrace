"""8D 조사 그래프 (스펙 06 범위 B).

흐름: D2 문제 기술 -> D3 격리 제안 -> D3 승인 -> D4 조사(에이전트 <-> 도구 반복) -> 보고서 -> 검증

- D2와 D3 제안은 코드로 돈다. 임시 격리는 빠르고 매번 같아야 하고, 에이전트에게 기대하는 판단은
  첫 분석 결과를 보고 다음 확인을 고르는 D4에 있다. 그래도 도구는 Toolkit.call()로 불러 결과 ID를 남긴다.
- D4는 에이전트 노드와 도구 노드가 조건 간선으로 돈다. 도구 호출 한 번이 그래프 한 단계라 단계마다
  체크포인트가 남는다. 에이전트가 도구를 부르지 않으면 끝나고, 호출 수가 상한에 닿으면 보고서로 간다.
- 에이전트가 도구를 잘못 부르면 오류를 도구 결과(is_error)로 돌려주고 계속한다. 잘못된 호출도 상한에 든다.
- 보고서는 submit_report 도구를 tool_choice로 강제해 스키마대로 받는다.
- D3 승인(#58)과 검증(#59)은 아직 통과 노드다. harness, cases 설정은 #59, #61에서 쓴다.
"""

from dataclasses import asdict, dataclass
from typing import TypedDict

from fabtrace.agent.tools import Toolkit

DEFAULT_MAX_TOOL_CALLS = 12


@dataclass(frozen=True)
class AgentConfig:
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS   # D4 도구 호출 상한. E7에서 조건마다 같게 둔다
    harness: bool = True                           # 인용 규칙과 검증 노드 (#59)
    cases: bool = False                            # 과거 사례 검색 (#61)
    max_tokens: int = 2048                         # LLM 응답 한 번의 최대 토큰

    def __post_init__(self):
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls는 1 이상")

    def to_dict(self) -> dict:
        return asdict(self)


class InvestigationState(TypedDict, total=False):
    config: dict
    problem: str                 # D2 문제 기술
    excursions: list[dict]       # D2 monitor 결과의 이상 구간
    monitor_id: str
    proposal: list[dict]         # D3 이상 구간별 제안 (원인 후보, 근거 결과 ID, 보류 로트)
    proposed_lots: list[str]
    approved_lots: list[str]     # D3 승인 후 확정된 보류 로트
    messages: list[dict]         # D4 대화 (Anthropic 메시지 형식)
    tool_calls: int              # D4 도구 호출 수
    stopped_by_cap: bool         # 상한에 닿아 D4가 끝났는지
    report: dict                 # submit_report 입력
    verified: bool


# ---------------------------------------------------------------------- D2, D3 (코드)
def describe_problem(kit: Toolkit) -> dict:
    """D2: 공장 전체 관리도의 이상 구간으로 문제를 기술한다."""
    out = kit.call("monitor")
    excursions = out["excursions"]
    if not excursions:
        lines = ["공장 전체 관리도에서 이상 구간이 없다."]
    else:
        lines = ["공장 전체 관리도에서 다음 이상 구간이 나왔다."]
        for x in excursions:
            s, e = x["window"]
            lines.append(f"- {x['pattern']}: 팹 아웃 {s}~{e}일, 웨이퍼 {x['wafers']}장 중 불량 {x['defects']}장, "
                         f"하루 최대 불량률 {x['max_p']:.3f} (중심선 {x['center']:.3f})")
    lines.append(f"근거: {out['result_id']}")
    return {"problem": "\n".join(lines), "excursions": excursions, "monitor_id": out["result_id"]}


def propose_containment(kit: Toolkit, excursions: list[dict]) -> dict:
    """D3 제안: 이상 구간마다 유의한 1위 챔버를 원인 후보로 보고 그 보류 로트를 제안한다.

    고정 파이프라인과 같은 규칙이다(노출 기간은 exposure 방법). 유의한 챔버가 없으면 보류하지 않는다.
    """
    proposal, lots = [], set()
    for x in excursions:
        pattern, window = x["pattern"], x["window"]
        c = kit.call("commonality", pattern=pattern, window=window)
        entry = {"pattern": pattern, "window": window, "unit": None, "commonality_id": c["result_id"],
                 "contain_id": None, "lots": []}
        if c["significant"]:
            unit = c["significant"][0]
            k = kit.call("contain", unit=unit, pattern=pattern, window=window)
            entry |= {"unit": unit, "contain_id": k["result_id"], "lots": k["lots"]}
            lots |= set(k["lots"])
        proposal.append(entry)
    return {"proposal": proposal, "proposed_lots": sorted(lots)}
