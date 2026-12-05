"""8D 조사 그래프 (스펙 06 범위 B).

흐름: D2 문제 기술 -> D3 격리 제안 -> D3 승인 -> D4 조사(에이전트 <-> 도구 반복) -> 보고서 -> 검증

- D2와 D3 제안은 코드로 돈다. 임시 격리는 빠르고 매번 같아야 하고, 에이전트에게 기대하는 판단은
  첫 분석 결과를 보고 다음 확인을 고르는 D4에 있다. 그래도 도구는 Toolkit.call()로 불러 결과 ID를 남긴다.
- D4는 에이전트 노드와 도구 노드가 조건 간선으로 돈다. 도구 호출 한 번이 그래프 한 단계라 단계마다
  체크포인트가 남는다. 에이전트가 도구를 부르지 않으면 끝나고, 호출 수가 상한에 닿으면 보고서로 간다.
- 에이전트가 도구를 잘못 부르면 오류를 도구 결과(is_error)로 돌려주고 계속한다. 잘못된 호출도 상한에 든다.
- 보고서는 submit_report 도구를 tool_choice로 강제해 스키마대로 받는다. 원인마다 인용 결과 ID가 필드로
  있어 검증 노드(#59)가 바로 읽는다. 숫자 필드는 #59에서 더한다.
- D3 승인: auto_approve가 아니면 interrupt()로 멈추고 제안을 호출한 쪽에 넘긴다. 사람은 승인하거나
  로트를 추가, 제외해 재개한다(check_decision). 노드는 상태만 읽고 써서, 재개할 때 다시 돌아도 부작용이 없다.
  멈추려면 체크포인터가 필요하다. 체크포인터는 인자로 받아, 여러 워커가 재개하는 환경에서는 공유
  체크포인터로 바꿔 끼운다.
- 검증(하네스): verify.py로 보고서의 인용과 숫자를 도구 출력과 대조한다. harness=True이면 위반을
  submit_report 호출의 오류 결과로 돌려줘 다시 쓰게 하고(max_rewrites번까지), 그래도 근거 없는 원인이
  남으면 코드가 그 원인을 내리고 "원인 미확정"으로 둔다. 숫자 위반은 표시만 한다. harness=False이면
  검사만 하고 위반 수를 남긴다(E7 비교용). 검사 결과는 매번 verifications에 쌓인다.
- cases 설정은 #61에서 쓴다.
"""

import json
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from fabtrace.agent.tools import TOOL_SPECS, Toolkit
from fabtrace.agent.verify import verify_report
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
- D3에서 승인된 보류 로트는 {n_approved}개다({approved_by}). 최종 보류 목록은 승인 목록에 containment.cited로
  인용한 contain 결과의 로트를 더해 정해진다. 보류를 더할 근거가 있으면 그 contain result_id를 인용한다.
- 보류 해제는 사람만 한다. 풀어도 된다고 보면 next_actions에 근거와 함께 적는다."""

REPORT_TOOL = "submit_report"
REWRITE_PROMPT = """보고서에 다음 문제가 있다. 도구 결과와 맞게 고쳐 submit_report로 다시 제출하라.
- 숫자는 인용한 도구 결과에 있는 값만 쓴다.
- 원인은 그 단위가 q < 0.05로 유의한 commonality 결과를 인용해야 한다. 그런 결과가 없으면 원인에서 빼고
  cause_undetermined를 true로 한다.
{violations}"""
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
                "lift": {"type": "number", "description": "인용한 공통성 분석에서 이 단위의 lift"},
                "q": {"type": "number", "description": "인용한 공통성 분석에서 이 단위의 q-value"},
                "statement": {"type": "string", "description": "원인 서술"},
                "cited": {"type": "array", "items": {"type": "string"},
                          "description": "근거 result_id. 이 단위가 q < 0.05로 유의한 commonality 결과를 포함해야 한다"}},
            "required": ["unit", "pattern", "window", "lift", "q", "statement", "cited"]}},
        "cause_undetermined": {"type": "boolean", "description": "원인을 특정하지 못했으면 true"},
        "containment": {"type": "object", "properties": {
            "statement": {"type": "string", "description": "보류 범위와 이유"},
            "cited": {"type": "array", "items": {"type": "string"},
                      "description": "근거 result_id. 여기 인용한 contain 결과의 로트가 승인 목록에 더해진다"}},
            "required": ["statement", "cited"]},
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
    max_rewrites: int = 2                          # 검증 위반으로 보고서를 다시 쓰게 하는 최대 횟수
    auto_approve: bool = False                     # D3 제안을 사람 확인 없이 승인 (E7, 자동 실행)

    def __post_init__(self):
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls는 1 이상")
        if self.max_rewrites < 0:
            raise ValueError("max_rewrites는 0 이상")

    def to_dict(self) -> dict:
        return asdict(self)


class InvestigationState(TypedDict, total=False):
    fab: dict                    # 어느 팹인지 (예: 시나리오, 시드). 다른 워커가 팹 데이터를 다시 불러올 때 쓴다
    config: dict
    problem: str                 # D2 문제 기술
    excursions: list[dict]       # D2 monitor 결과의 이상 구간
    monitor_id: str
    proposal: list[dict]         # D3 이상 구간별 제안 (원인 후보, 근거 결과 ID, 보류 로트)
    proposed_lots: list[str]
    approved_lots: list[str]     # D3 승인 후 확정된 보류 로트
    approval: dict               # 승인 결정 (action, add, remove, note, by)
    containment: dict            # 최종 보류 (final_lots, added_lots, added_from, ignored_cited)
    messages: list[dict]         # D4 대화 (Anthropic 메시지 형식)
    tool_calls: int              # D4 도구 호출 수
    stopped_by_cap: bool         # 상한에 닿아 D4가 끝났는지
    report: dict                 # submit_report 입력
    verified: bool               # 마지막 검증에 위반이 없었는지
    verification: dict           # 마지막 검증 결과 (verify.Verification.to_dict)
    verifications: list[dict]    # 검증할 때마다의 결과. 첫 번째가 하네스 개입 전이다
    rewrites: int                # 다시 쓰게 한 횟수
    demoted_causes: list[dict]   # 근거가 없어 하네스가 내린 원인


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
    lines += _approval_lines(state) + ["",
              "D4 원인 조사를 시작하라. 첫 분석 결과가 충분한지 보고, 필요하면 다른 단위, 다른 구간, "
              "제외 분석, 노출 기간, 로트 이력을 확인하라."]
    return "\n".join(lines)


# ---------------------------------------------------------------------- D3 승인
APPROVAL_ACTIONS = ("approve", "modify")


def check_decision(decision: dict, proposed_lots: list[str], known_lots: set[str]) -> dict:
    """사람의 승인 결정을 검사해 정규화한다. 잘못되면 ValueError.

    - {"action": "approve", "note": ...}: 제안 그대로 승인
    - {"action": "modify", "add": [...], "remove": [...], "note": ...}: 이력에 있는 로트를 추가하고,
      제안에 있던 로트를 뺀다. 둘 중 하나는 있어야 한다.
    """
    if not isinstance(decision, dict) or decision.get("action") not in APPROVAL_ACTIONS:
        raise ValueError(f"승인 결정의 action은 {', '.join(APPROVAL_ACTIONS)} 중 하나")
    action = decision["action"]
    add, remove = sorted(set(decision.get("add") or [])), sorted(set(decision.get("remove") or []))
    unknown_keys = set(decision) - {"action", "add", "remove", "note"}
    if unknown_keys:
        raise ValueError(f"알 수 없는 키 {sorted(unknown_keys)}")
    if action == "approve" and (add or remove):
        raise ValueError("approve에는 add, remove를 줄 수 없다. 바꾸려면 modify")
    if action == "modify":
        if not add and not remove:
            raise ValueError("modify에는 add나 remove가 있어야 한다")
        proposed = set(proposed_lots)
        if bad := [lot for lot in add if lot not in known_lots]:
            raise ValueError(f"이력에 없는 로트를 추가할 수 없다: {bad}")
        if bad := [lot for lot in add if lot in proposed]:
            raise ValueError(f"이미 제안에 있는 로트다: {bad}")
        if bad := [lot for lot in remove if lot not in proposed]:
            raise ValueError(f"제안에 없는 로트는 뺄 수 없다: {bad}")
    return {"action": action, "add": add, "remove": remove, "note": str(decision.get("note") or "")}


def apply_decision(proposed_lots: list[str], decision: dict) -> list[str]:
    return sorted((set(proposed_lots) | set(decision["add"])) - set(decision["remove"]))


def approval_request(state: InvestigationState) -> dict:
    """멈출 때 사람에게 보여 줄 값. JSON으로 바꿀 수 있어야 한다."""
    return {"stage": "d3_approval", "problem": state["problem"], "proposal": state["proposal"],
            "proposed_lots": state["proposed_lots"]}


def _approval_lines(state: InvestigationState) -> list[str]:
    a = state.get("approval") or {}
    who = {"human": "사람 승인", "auto": "자동 승인"}.get(a.get("by"), "승인")
    line = f"승인된 보류 로트: {len(state.get('approved_lots', []))}개 ({who})"
    if a.get("action") == "modify":
        line += f", 추가 {len(a['add'])}개, 제외 {len(a['remove'])}개"
    lines = [line]
    if a.get("note"):
        lines.append(f"승인 메모: {a['note']}")
    return lines


def final_containment(kit: Toolkit, approved_lots: list[str], cited: list[str]) -> dict:
    """최종 보류 = 승인 목록 + 인용한 contain 결과의 로트. 로트 ID는 코드가 정하므로 LLM이 지어낼 수 없다.

    - 저장소에 있는 contain 결과만 로트를 더한다(added_from). 다른 도구 결과는 근거일 뿐 로트를 더하지 않는다.
    - 저장소에 없는 인용은 ignored_cited에 남긴다. 지어낸 ID이거나, 다른 워커가 만든 결과다. 검증은 #59.
    """
    added_from, ignored, lots = [], [], set(approved_lots)
    for rid in dict.fromkeys(cited):  # 순서를 지키며 중복 제거
        if rid not in kit.store:
            ignored.append(rid)
        elif kit.store.get(rid).tool == "contain":
            added_from.append(rid)
            lots |= set(kit.store.get(rid).summary["lots"])
    final = sorted(lots)
    return {"final_lots": final, "added_lots": sorted(set(final) - set(approved_lots)),
            "added_from": added_from, "ignored_cited": ignored}


# ---------------------------------------------------------------------- 그래프
def _tool_uses(message: dict) -> list[dict]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [b for b in content if b.get("type") == "tool_use"]


def build_graph(kit: Toolkit, llm: LLM, config: AgentConfig = AgentConfig(), checkpointer=None):
    """checkpointer가 없으면 D3에서 멈출 수 없으므로 auto_approve여야 한다."""
    if checkpointer is None and not config.auto_approve:
        raise ValueError("사람 승인으로 멈추려면 checkpointer가 필요하다. auto_approve=True이거나 checkpointer를 준다")
    cap = config.max_tool_calls
    system = SYSTEM_PROMPT.format(max_tool_calls=cap)
    known_lots = set(kit.genealogy["lot_id"])

    def d2(state: InvestigationState) -> dict:
        return describe_problem(kit) | {"config": config.to_dict(), "tool_calls": 0, "stopped_by_cap": False}

    def d3_propose(state: InvestigationState) -> dict:
        return propose_containment(kit, state["excursions"])

    def d3_approve(state: InvestigationState) -> dict:
        if config.auto_approve:
            decision, by = {"action": "approve", "note": "자동 승인"}, "auto"
        else:
            decision, by = interrupt(approval_request(state)), "human"
        decision = check_decision(decision, state["proposed_lots"], known_lots)
        return {"approved_lots": apply_decision(state["proposed_lots"], decision), "approval": decision | {"by": by}}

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
        messages = list(state["messages"])
        last = messages[-1]
        submitted = [u for u in _tool_uses(last) if u["name"] == REPORT_TOOL] if last["role"] == "assistant" else []
        rewrites = state.get("rewrites", 0)
        if submitted:  # 검증 위반으로 다시 쓰게 한다. 제출 호출에 오류 결과로 위반을 돌려준다
            lines = "\n".join(f"- [{v['kind']}] {v['where']}: {v['detail']}"
                              for v in state["verification"]["violations"])
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": submitted[0]["id"], "is_error": True,
                 "content": REWRITE_PROMPT.format(violations=lines)}]})
            rewrites += 1
        else:
            a = state.get("approval") or {}
            approved_by = {"human": "사람 승인", "auto": "자동 승인"}.get(a.get("by"), "승인")
            instruction = {"type": "text", "text": REPORT_PROMPT.format(n_approved=len(state["approved_lots"]),
                                                                         approved_by=approved_by)}
            if last["role"] == "user":  # 도구 결과 뒤라면 같은 사용자 메시지에 붙인다
                messages[-1] = {"role": "user", "content": _as_blocks(last["content"]) + [instruction]}
            else:
                messages.append({"role": "user", "content": [instruction]})
        resp = llm.create(messages, system=system, tools=TOOL_SPECS + [REPORT_SPEC], max_tokens=config.max_tokens,
                          tool_choice={"type": "tool", "name": REPORT_TOOL})
        uses = [u for u in _tool_uses({"content": resp["content"]}) if u["name"] == REPORT_TOOL]
        if not uses:
            raise RuntimeError(f"보고서 응답에 {REPORT_TOOL} 호출이 없음")
        report_input = uses[0]["input"]
        cited = (report_input.get("containment") or {}).get("cited") or []
        return {"messages": messages + [{"role": "assistant", "content": resp["content"]}], "rewrites": rewrites,
                "report": report_input, "containment": final_containment(kit, state["approved_lots"], cited)}

    def verify(state: InvestigationState) -> dict:
        c = state["containment"]
        context = [len(state["proposed_lots"]), len(state["approved_lots"]), len(c["final_lots"]),
                   len(c["added_lots"])]
        v = verify_report(state["report"], kit.store, context)
        out = {"verification": v.to_dict(), "verified": v.ok,
               "verifications": state.get("verifications", []) + [v.to_dict()]}
        if config.harness and not v.ok and not _will_rewrite(state, v.ok):
            # 다시 쓰게 할 수 없으면 근거 없는 원인을 내린다. 숫자 위반은 표시만 한다
            report = dict(state["report"])
            causes = report.get("causes") or []
            kept = [x for x, ok in zip(causes, v.cause_supported) if ok]
            demoted = [x for x, ok in zip(causes, v.cause_supported) if not ok]
            if demoted:
                report["causes"] = kept
                report["cause_undetermined"] = report.get("cause_undetermined", False) or not kept
                out |= {"report": report, "demoted_causes": demoted}
        return out

    def _will_rewrite(state: InvestigationState, ok: bool) -> bool:
        return config.harness and not ok and state.get("rewrites", 0) < config.max_rewrites

    def after_verify(state: InvestigationState) -> str:
        return "report" if _will_rewrite(state, state["verified"]) else END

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
    g.add_conditional_edges("verify", after_verify, ["report", END])
    return g.compile(checkpointer=checkpointer)


def _as_blocks(content) -> list[dict]:
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


class Investigation:
    """조사 하나. start()로 시작해 D3에서 멈추면 pending에 승인 요청이 있고, resume(decision)으로 이어간다.

    - thread_id가 조사 ID다. 같은 체크포인터와 thread_id로 Investigation을 새로 만들면 멈춘 조사를 이어받는다.
      다른 워커가 이어받는 상황이 이것이다. 그 워커는 fab 정보로 팹 데이터를 다시 불러와 Toolkit을 만든다.
    - 이어받은 Toolkit의 결과 저장소는 비어 있다. 결과 ID는 인자로 정해지므로 같은 호출을 다시 하면 같은
      ID가 나오지만, 앞 워커의 결과를 저장소에서 바로 꺼낼 수는 없다. 공유 저장소는 백로그로 남긴다.
    - 체크포인터 기본값은 메모리다. 프로세스 밖에 남기려면 공유 체크포인터(Postgres 등)를 넘긴다.
    """

    def __init__(self, kit: Toolkit, llm: LLM, config: AgentConfig = AgentConfig(), checkpointer=None,
                 thread_id: str | None = None):
        self.kit, self.config = kit, config
        self.checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
        self.thread_id = thread_id or uuid.uuid4().hex
        self.graph = build_graph(kit, llm, config, self.checkpointer)
        self._run_config = {"configurable": {"thread_id": self.thread_id},
                            "recursion_limit": recursion_limit(config)}

    def start(self, fab: dict | None = None) -> InvestigationState:
        if self._snapshot().values:
            raise RuntimeError(f"조사 {self.thread_id}는 이미 시작했다. 이어가려면 resume()")
        self.graph.invoke({"fab": fab or {}}, self._run_config)
        return self.state

    def resume(self, decision: dict) -> InvestigationState:
        """D3 승인 결정으로 이어간다. 결정이 잘못되면 ValueError를 내고 조사는 멈춘 채로 남는다."""
        request = self.pending
        if request is None:
            raise RuntimeError(f"조사 {self.thread_id}는 승인을 기다리고 있지 않다")
        decision = check_decision(decision, request["proposed_lots"], set(self.kit.genealogy["lot_id"]))
        self.graph.invoke(Command(resume=decision), self._run_config)
        return self.state

    @property
    def pending(self) -> dict | None:
        """승인을 기다리면 승인 요청(approval_request), 아니면 None."""
        for task in self._snapshot().tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    @property
    def done(self) -> bool:
        snap = self._snapshot()
        return bool(snap.values) and not snap.next

    @property
    def state(self) -> InvestigationState:
        return self._snapshot().values

    def _snapshot(self):
        return self.graph.get_state(self._run_config)


def run_investigation(kit: Toolkit, llm: LLM, config: AgentConfig = AgentConfig(),
                      fab: dict | None = None) -> InvestigationState:
    """조사 하나를 D3 자동 승인으로 끝까지 돌려 마지막 상태를 돌려준다 (E7, 테스트)."""
    config = replace(config, auto_approve=True)
    return build_graph(kit, llm, config).invoke({"fab": fab or {}},
                                                config={"recursion_limit": recursion_limit(config)})


def recursion_limit(config: AgentConfig) -> int:
    """그래프 단계 상한. D4는 도구 호출 한 번에 에이전트와 도구 두 단계, 재작성은 보고서와 검증 두 단계를 쓴다."""
    return 2 * config.max_tool_calls + 2 * config.max_rewrites + 20
