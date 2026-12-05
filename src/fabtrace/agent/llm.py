"""LLM 클라이언트와 기록 후 재생 (스펙 06 범위 B).

- 모드:
  - live: 실제 API를 부른다.
  - record: 실제 API를 부르고, 요청과 응답을 재생 기록(Cassette)에 쓴다.
  - replay: API를 부르지 않고 재생 기록에서 응답을 찾는다. anthropic 패키지도 불러오지 않는다.
- 재생 키: 요청 전체(모델, 시스템 프롬프트, 메시지, 도구 정의, 도구 선택, 최대 토큰)의 해시다. 요청이 조금이라도
  바뀌면 기록에 없는 요청이 되어 예외를 낸다. 호출 순서로 찾으면 요청이 바뀌어도 옛 응답을 조용히
  돌려주므로, "같은 입력이면 같은 보고서"를 CI에서 확인하는 의미가 없어진다.
- 기록에 없는 요청이면 몇 번째 호출인지, 기록에서 가장 비슷한 요청과 어느 필드가 다른지 알려 준다.
- 응답은 내용(content), 멈춘 이유, 모델, 토큰 수만 남긴다. 응답 ID처럼 실행마다 달라지는 값은 버린다.
- 모델은 인자나 FABTRACE_LLM_MODEL, API 키는 ANTHROPIC_API_KEY에서 읽는다. 키는 live, record에만 필요하다.
- 온도: anthropic SDK 2.x의 messages.create에는 temperature 인자가 없어 보내지 않는다. 스펙 06의 "온도
  고정"은 지킬 수 없으므로, 출력의 분산은 E7에서 같은 시드를 3번 반복해 보고한다.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fabtrace.agent.trace import Tracer

MODES = ("live", "record", "replay")
MODEL_ENV = "FABTRACE_LLM_MODEL"
DEFAULT_MAX_TOKENS = 2048
REQUEST_FIELDS = ("model", "system", "messages", "tools", "tool_choice", "max_tokens")
KEY_HEX = 16
CASSETTE_VERSION = 1


class ReplayMissError(LookupError):
    """replay 모드에서 기록에 없는 요청이 왔다."""


def _drop_none(x):
    if isinstance(x, dict):
        return {k: _drop_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, (list, tuple)):
        return [_drop_none(v) for v in x]
    return x


def build_request(model: str, messages: list[dict], system: str | None = None, tools: list[dict] | None = None,
                  max_tokens: int = DEFAULT_MAX_TOKENS, tool_choice: dict | None = None) -> dict:
    """API에 보낼 요청. 값이 None인 필드는 뺀다. JSON을 한 번 거쳐 튜플과 리스트를 같게 만든다."""
    req = {"model": model, "system": system, "messages": messages, "tools": tools or None,
           "tool_choice": tool_choice, "max_tokens": max_tokens}
    return json.loads(json.dumps(_drop_none(req), ensure_ascii=False))


def request_key(request: dict) -> str:
    text = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:KEY_HEX]


def normalize_response(message: Any) -> dict:
    """SDK 응답(Message)이나 dict에서 재생에 필요한 값만 남긴다."""
    d = message.model_dump(mode="json") if hasattr(message, "model_dump") else dict(message)
    usage = d.get("usage") or {}
    return _drop_none({
        "content": d.get("content", []),
        "stop_reason": d.get("stop_reason"),
        "model": d.get("model"),
        "usage": {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
    })


@dataclass
class Cassette:
    """요청 키 -> {request, response}. 키 순서대로 저장해 같은 기록은 같은 파일이 된다."""
    path: Path
    entries: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, missing_ok: bool = False) -> "Cassette":
        path = Path(path)
        if not path.exists():
            if missing_ok:
                return cls(path)
            raise FileNotFoundError(f"재생 기록이 없음: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != CASSETTE_VERSION:
            raise ValueError(f"재생 기록 형식 {data.get('version')}은 지원하지 않음 (지원: {CASSETTE_VERSION})")
        return cls(path, data["entries"])

    def put(self, key: str, request: dict, response: dict) -> None:
        self.entries[key] = {"request": request, "response": response}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": CASSETTE_VERSION, "entries": dict(sorted(self.entries.items()))}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def nearest(self, request: dict) -> tuple[str, list[str]] | None:
        """다른 필드가 가장 적은 기록과 그 필드 목록. 같으면 앞부분 메시지가 더 길게 같은 기록을 고른다."""
        best, best_score = None, None
        for key, entry in self.entries.items():
            diff = _diff_fields(entry["request"], request)
            score = (len(diff), -_common_prefix(entry["request"].get("messages", []), request.get("messages", [])))
            if best_score is None or score < best_score:
                best, best_score = (key, diff), score
        return best


def _common_prefix(a: list, b: list) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _diff_fields(a: dict, b: dict) -> list[str]:
    out = []
    for f in REQUEST_FIELDS:
        if a.get(f) == b.get(f):
            continue
        if f == "messages":
            ma, mb = a.get(f, []), b.get(f, [])
            i = _common_prefix(ma, mb)
            out.append(f"messages[{i}] (기록 {len(ma)}개, 요청 {len(mb)}개)")
        else:
            out.append(f)
    return out


class LLMClient:
    """create(messages, ...)는 정규화한 응답 dict를 돌려준다."""

    def __init__(self, mode: str = "replay", cassette: Cassette | None = None, model: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS, tracer: Tracer | None = None, sdk: Any = None):
        if mode not in MODES:
            raise ValueError(f"알 수 없는 모드 {mode!r}. 가능한 값: {', '.join(MODES)}")
        if mode in ("record", "replay") and cassette is None:
            raise ValueError(f"{mode} 모드에는 재생 기록(cassette)이 필요함")
        self.model = model or os.environ.get(MODEL_ENV)
        if not self.model:
            raise ValueError(f"모델이 없음. model 인자나 {MODEL_ENV} 환경 변수로 정한다.")
        self.mode, self.cassette = mode, cassette
        self.max_tokens = max_tokens
        self.tracer = tracer
        self._sdk = sdk
        self.calls = 0

    def create(self, messages: list[dict], system: str | None = None, tools: list[dict] | None = None,
               max_tokens: int | None = None, tool_choice: dict | None = None) -> dict:
        """tool_choice 예: {"type": "tool", "name": "submit_report"}는 그 도구를 반드시 부르게 한다."""
        req = build_request(self.model, messages, system, tools, max_tokens or self.max_tokens, tool_choice)
        key = request_key(req)
        index, self.calls = self.calls, self.calls + 1
        start = time.perf_counter()
        try:
            resp = self._respond(index, key, req)
        except Exception as e:
            self._trace(key, req, None, f"{type(e).__name__}: {e}", start)
            raise
        self._trace(key, req, resp, None, start)
        return resp

    def _respond(self, index: int, key: str, req: dict) -> dict:
        if self.mode == "replay":
            entry = self.cassette.entries.get(key)
            if entry is None:
                raise ReplayMissError(self._miss_message(index, key, req))
            return entry["response"]
        resp = normalize_response(self._client().messages.create(**req))
        if self.mode == "record":
            self.cassette.put(key, req, resp)
            self.cassette.save()  # 중간에 실패해도 그때까지의 기록은 남긴다
        return resp

    def _client(self):
        if self._sdk is None:
            import anthropic  # live, record에서만 필요하다
            self._sdk = anthropic.Anthropic()
        return self._sdk

    def _miss_message(self, index: int, key: str, req: dict) -> str:
        msg = f"재생 기록 {self.cassette.path}에 {index + 1}번째 호출(키 {key})의 요청이 없음."
        near = self.cassette.nearest(req)
        if near is not None:
            msg += f" 가장 비슷한 기록 {near[0]}과 다른 필드: {', '.join(near[1])}."
        return msg + " 요청을 바꿨다면 record 모드로 다시 기록한다."

    def _trace(self, key: str, req: dict, resp: dict | None, error: str | None, start: float) -> None:
        if self.tracer is None:
            return
        self.tracer.llm(mode=self.mode, model=self.model, request_key=key, request=req, response=resp,
                        usage=(resp or {}).get("usage"), error=error, elapsed_s=time.perf_counter() - start)
