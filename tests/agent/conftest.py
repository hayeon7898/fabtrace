"""도구 테스트용 가상 팹. 예측은 정답 패턴을 그대로 쓰는 가짜 예측기라 분류기 없이 CI에서 돈다."""

import pandas as pd
import pytest

from fabtrace.agent.tools import Toolkit
from fabtrace.sim.inject import build_wafers, ground_truth


@pytest.fixture(scope="session")
def s1_run(genealogy, fab, s1):
    counts = {"none": 11000, "Edge-Ring": 800, "Edge-Loc": 400, "Center": 350, "Loc": 300}
    labels = [c for c, n in counts.items() for _ in range(n)]
    pool = pd.DataFrame({"label": labels}, index=range(len(labels)))
    wafers = build_wafers(genealogy, s1, fab, pool, seed=42)
    gt = ground_truth(s1, fab, wafers, 42, genealogy)
    preds = wafers[["wafer_id"]].assign(pred_pattern=wafers["true_pattern"])
    return wafers, gt, preds


@pytest.fixture
def kit(s1_run, genealogy, fab):
    """테스트마다 새 저장소. 이력과 예측은 세션에서 공유하므로 수정하지 말 것."""
    return Toolkit(s1_run[2], genealogy, fab.start_date)


class ScriptedLLM:
    """정해진 응답을 차례로 돌려주는 가짜 LLM. 응답이 다 떨어지면 마지막 응답을 반복한다.

    응답은 dict이거나, 요청(kwargs)을 받아 dict를 돌려주는 함수다. 받은 요청은 requests에 남는다.
    """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self._ids = 0

    def create(self, messages, system=None, tools=None, max_tokens=None, tool_choice=None):
        req = {"messages": [dict(m) for m in messages], "system": system, "tools": tools,
               "max_tokens": max_tokens, "tool_choice": tool_choice}
        self.requests.append(req)
        i = min(len(self.requests) - 1, len(self.responses) - 1)
        resp = self.responses[i]
        return resp(req) if callable(resp) else resp

    # 응답 만들기
    @staticmethod
    def text(t: str) -> dict:
        return {"content": [{"type": "text", "text": t}], "stop_reason": "end_turn"}

    def call(self, *uses: tuple[str, dict], text: str | None = None) -> dict:
        """uses: (도구 이름, 인자) 여러 개. 응답 하나에 도구 호출을 여러 번 넣을 수 있다."""
        content = [{"type": "text", "text": text}] if text else []
        for name, args in uses:
            self._ids += 1
            content.append({"type": "tool_use", "id": f"toolu_{self._ids:03d}", "name": name, "input": args})
        return {"content": content, "stop_reason": "tool_use"}


@pytest.fixture
def scripted():
    return ScriptedLLM
