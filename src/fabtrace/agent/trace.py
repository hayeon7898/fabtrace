"""추적 기록: 도구 호출과 LLM 호출을 호출 하나당 JSONL 한 줄로 남긴다 (스펙 06 범위 B).

- 이벤트 종류: tool(도구 호출), llm(LLM 호출). 순서 번호 seq는 0부터 실행 안에서 이어진다.
- tool: 도구 이름, 인자, 결과 ID, 에이전트에게 준 요약, 저장된 결과를 다시 썼는지(cached), 오류.
  요약을 남기는 이유: 실행이 끝난 뒤에도 에이전트가 무엇을 보고 판단했는지 알 수 있어야 한다.
- llm: 모드, 모델, 요청 키, 요청, 응답, 토큰 수.
- elapsed_s만 실행마다 달라진다. 재생 결과를 비교할 때는 이 필드를 뺀다(without_timing).
- 재생 기록(llm.Cassette)과는 따로 둔다. 재생 기록은 테스트 입력이고, 추적 기록은 실행 산출물이다.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

TIMING_FIELDS = ("elapsed_s",)


@dataclass
class Tracer:
    """path를 주면 이벤트마다 한 줄씩 덧붙여 쓴다. 없으면 메모리에만 둔다."""
    path: Path | None = None
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.path is not None:
            self.path = Path(self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")  # 같은 경로로 다시 실행하면 새로 쓴다

    def tool(self, name: str, args: dict, *, result_id: str | None = None, summary: dict | None = None,
             cached: bool = False, error: str | None = None, elapsed_s: float = 0.0) -> dict:
        return self._emit({"kind": "tool", "tool": name, "args": args, "result_id": result_id,
                           "summary": summary, "cached": cached, "error": error, "elapsed_s": elapsed_s})

    def llm(self, *, mode: str, model: str, request_key: str, request: dict, response: dict | None,
            usage: dict | None, error: str | None = None, elapsed_s: float = 0.0) -> dict:
        return self._emit({"kind": "llm", "mode": mode, "model": model, "request_key": request_key,
                           "request": request, "response": response, "usage": usage, "error": error,
                           "elapsed_s": elapsed_s})

    def _emit(self, event: dict) -> dict:
        event = {"seq": len(self.events)} | event
        self.events.append(event)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return event

    def count(self, kind: str | None = None) -> int:
        return sum(1 for e in self.events if kind is None or e["kind"] == kind)


def read_trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def without_timing(events: list[dict]) -> list[dict]:
    """실행마다 달라지는 필드를 뺀 이벤트. 재생 결과 비교에 쓴다."""
    return [{k: v for k, v in e.items() if k not in TIMING_FIELDS} for e in events]
