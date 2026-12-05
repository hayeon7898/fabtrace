"""8D 조사 그래프 (스펙 06 범위 B).

흐름: D2 문제 기술 -> D3 격리 제안 -> D3 승인 -> D4 조사(에이전트 <-> 도구 반복) -> 보고서 -> 검증

- D2와 D3 제안은 코드로 돈다. 임시 격리는 빠르고 매번 같아야 하고, 에이전트에게 기대하는 판단은
  첫 분석 결과를 보고 다음 확인을 고르는 D4에 있다. 그래도 도구는 Toolkit.call()로 불러 결과 ID를 남긴다.
- D4는 에이전트 노드와 도구 노드가 조건 간선으로 돈다. 도구 호출 한 번이 그래프 한 단계라 단계마다
  체크포인트가 남는다. 에이전트가 도구를 부르지 않으면 끝나고, 호출 수가 상한에 닿으면 보고서로 간다.
- 에이전트가 도구를 잘못 부르면 오류를 도구 결과(is_error)로 돌려주고 계속한다. 잘못된 호출도 상한에 든다.
- 보고서는 submit_report 도구를 tool_choice로 강제해 스키마대로 받는다. 원인마다 인용 결과 ID가 필드로
  있어 검증 노드(#59)가 바로 읽는다. 숫자 필드는 #59에서 더한다.
- D3 승인(#58)과 검증(#59)은 아직 통과 노드다. harness, cases 설정은 #59, #61에서 쓴다.
"""

import json
from dataclasses import asdict, dataclass
from typing import Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from fabtrace.agent.tools import TOOL_SPECS, Toolkit
from fabtrace.analysis.pipeline import DEFECT_PATTERNS

DEFAULT_MAX_TOOL_CALLS = 12

SYSTEM_PROMPT = """너는 반도체 팹의 품질 엔지니어(QE)로 8D 조사의 D4(원인 조사)를 맡는다.
- 계산하지 않는다. 숫자는 도구 결과에서만 가져온다.
- 도구 결과마다 result_id가 있다. 근거를 말할 때 result_id를 함께 적는다.
- 원인은 하나가 아닐 수 있다. 설비 전체가 원인일 수도, 원인이 없을 수도 있다.
- 첫 분석 결과를 보고 다음에 무엇을 확인할지 고른다. 충분히 확인했으면 도구를 더 부르지 말고 결론을 짧게 말한다.
- 도구는 최대 {max_tool_calls}번 부를 수 있다."""

CAP_MESSAGE = "도구 호출 상한({max_tool_calls}번)에 닿아 실행하지 않았다."

REPORT_PROMPT = """조사를 마친다. submit_report로 8D 보고서를 제출하라.
- 숫자와 근거는 도구 결과에서만 가져오고, 주장마다 근거 result_id를 cited에 적는다.
- 원인을 특정하지 못했으면 causes를 비우고 cause_undetermined를 true로 한다.
- D3에서 승인된 보류 로트는 {n_approved}개다. 조사 결과로 보류 목록을 바꿨다면 그 근거 result_id를 적는다."""

REPORT_TOOL = "submit_report"
_CITED = {"type": "array", "items": {"type": "string"}, "description": "근거 도구 결과의 result_id"}
REPORT_SPEC = {
    "name": REPORT_TOOL,
    "description": "8D 조사 보고서를 제출한다.",
    "input_schema": {"type": "object", "properties": {
        "summary": {"type": "string", "description": "조사 결과 요약 두세 문장"},
        "causes": {"type": "array", "description": "특정한 원인. 없으면 빈 목록", "items": {
            "type": "object", "properties": {
                "unit": {"type": "string", "description": "원인 챔버나 설비"},
                "pattern": {"type": "string", "enum": list(DEFECT_PATTERNS)},
                "window": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
                           "description": "근거가 된 팹 아웃 날짜 구간"},
                "statement": {"type": "string", "description": "원인 서술"},
                "cited": _CITED},
            "required": ["unit", "pattern", "window", "statement", "cited"]}},
        "cause_undetermined": {"type": "boolean", "description": "원인을 특정하지 못했으면 true"},
        "containment": {"type": "object", "properties": {
            "lots": {"type": "array", "items": {"type": "string"}, "description": "최종 보류 로트"},
            "statement": {"type": "string", "description": "보류 범위와 이유"},
            "cited": _CITED},
            "required": ["lots", "statement", "cited"]},
        "next_actions": {"type": "array", "items": {"type": "string"}, "description": "다음 행동"}},
        "required": ["summary", "causes", "cause_undetermined", "containment", "next_actions"]},
}


class LLM(Protocol):
    def create(self, messages: list[dict], system: str | None = None, tools: list[dict] | None = None,
               max_tokens: int | None = None, tool_choice: dict | None = None) -> dict: ...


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


def d4_brief(state: InvestigationState) -> str:
    """D4를 시작할 때 에이전트에게 주는 첫 메시지: D2 문제 기술과 D3 제안."""
    lines = ["[D2 문제 기술]", state["problem"], "", "[D3 임시 격리 제안]"]
    if not state["proposal"]:
        lines.append("이상 구간이 없어 제안한 보류가 없다.")
    for p in state["proposal"]:
        s, e = p["window"]
        if p["unit"] is None:
            lines.append(f"- {p['pattern']} {s}~{e}일: 유의한 챔버 없음 ({p['commonality_id']}). 보류 없음.")
        else:
            lines.append(f"- {p['pattern']} {s}~{e}일: 원인 후보 {p['unit']} ({p['commonality_id']}), "
                         f"보류 로트 {len(p['lots'])}개 ({p['contain_id']})")
    lines += [f"승인된 보류 로트: {len(state.get('approved_lots', []))}개", "",
              "D4 원인 조사를 시작하라. 첫 분석 결과가 충분한지 보고, 필요하면 다른 단위, 다른 구간, "
              "제외 분석, 노출 기간, 로트 이력을 확인하라."]
    return "\n".join(lines)


# ---------------------------------------------------------------------- 그래프
def _tool_uses(message: dict) -> list[dict]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [b for b in content if b.get("type") == "tool_use"]


def build_graph(kit: Toolkit, llm: LLM, config: AgentConfig = AgentConfig()):
    cap = config.max_tool_calls
    system = SYSTEM_PROMPT.format(max_tool_calls=cap)

    def d2(state: InvestigationState) -> dict:
        return describe_problem(kit) | {"config": config.to_dict(), "tool_calls": 0, "stopped_by_cap": False}

    def d3_propose(state: InvestigationState) -> dict:
        return propose_containment(kit, state["excursions"])

    def d3_approve(state: InvestigationState) -> dict:
        return {"approved_lots": state["proposed_lots"]}  # 사람 확인은 #58

    def agent(state: InvestigationState) -> dict:
        messages = state.get("messages") or [{"role": "user", "content": d4_brief(state)}]
        resp = llm.create(messages, system=system, tools=TOOL_SPECS, max_tokens=config.max_tokens)
        return {"messages": messages + [{"role": "assistant", "content": resp["content"]}]}

    def tools(state: InvestigationState) -> dict:
        n, results = state["tool_calls"], []
        for use in _tool_uses(state["messages"][-1]):
            result = {"type": "tool_result", "tool_use_id": use["id"]}
            if n >= cap:
                result |= {"content": CAP_MESSAGE.format(max_tool_calls=cap), "is_error": True}
            else:
                n += 1
                try:
                    out = kit.call(use["name"], **(use.get("input") or {}))
                    result["content"] = json.dumps(out, ensure_ascii=False)
                except Exception as e:  # 잘못된 호출은 에이전트가 고칠 수 있게 돌려준다
                    result |= {"content": f"{type(e).__name__}: {e}", "is_error": True}
            results.append(result)
        return {"messages": state["messages"] + [{"role": "user", "content": results}],
                "tool_calls": n, "stopped_by_cap": n >= cap}

    def report(state: InvestigationState) -> dict:
        instruction = {"type": "text", "text": REPORT_PROMPT.format(n_approved=len(state["approved_lots"]))}
        messages = list(state["messages"])
        last = messages[-1]
        if last["role"] == "user":  # 도구 결과 뒤라면 같은 사용자 메시지에 붙인다
            messages[-1] = {"role": "user", "content": _as_blocks(last["content"]) + [instruction]}
        else:
            messages.append({"role": "user", "content": [instruction]})
        resp = llm.create(messages, system=system, tools=TOOL_SPECS + [REPORT_SPEC], max_tokens=config.max_tokens,
                          tool_choice={"type": "tool", "name": REPORT_TOOL})
        uses = [u for u in _tool_uses({"content": resp["content"]}) if u["name"] == REPORT_TOOL]
        if not uses:
            raise RuntimeError(f"보고서 응답에 {REPORT_TOOL} 호출이 없음")
        return {"messages": messages + [{"role": "assistant", "content": resp["content"]}],
                "report": uses[0]["input"]}

    def verify(state: InvestigationState) -> dict:
        return {"verified": True}  # 검증은 #59

    def after_agent(state: InvestigationState) -> str:
        return "tools" if _tool_uses(state["messages"][-1]) else "report"

    def after_tools(state: InvestigationState) -> str:
        return "report" if state["tool_calls"] >= cap else "agent"

    g = StateGraph(InvestigationState)
    for name, fn in [("d2", d2), ("d3_propose", d3_propose), ("d3_approve", d3_approve), ("agent", agent),
                     ("tools", tools), ("report", report), ("verify", verify)]:
        g.add_node(name, fn)
    g.add_edge(START, "d2")
    g.add_edge("d2", "d3_propose")
    g.add_edge("d3_propose", "d3_approve")
    g.add_edge("d3_approve", "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "report"])
    g.add_conditional_edges("tools", after_tools, ["agent", "report"])
    g.add_edge("report", "verify")
    g.add_edge("verify", END)
    return g.compile()


def _as_blocks(content) -> list[dict]:
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


def run_investigation(kit: Toolkit, llm: LLM, config: AgentConfig = AgentConfig()) -> InvestigationState:
    """조사 하나를 끝까지 돌려 마지막 상태를 돌려준다."""
    return build_graph(kit, llm, config).invoke({}, config={"recursion_limit": recursion_limit(config)})


def recursion_limit(config: AgentConfig) -> int:
    """그래프 단계 상한. D4는 도구 호출 한 번에 에이전트와 도구 두 단계를 쓴다."""
    return 2 * config.max_tool_calls + 20
