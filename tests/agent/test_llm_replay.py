"""LLM 기록 후 재생. 가짜 SDK로 기록하고, API 키와 anthropic 패키지 없이 재생한다."""

import itertools
import json
import sys

import pytest

from fabtrace.agent.llm import (Cassette, LLMClient, ReplayMissError, build_request, normalize_response,
                                request_key)
from fabtrace.agent.trace import Tracer

MODEL = "test-model"
TOOLS = [{"name": "commonality", "description": "공통성 분석",
          "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}}}]


class FakeMessage:
    def __init__(self, data):
        self.data = data

    def model_dump(self, mode="json"):
        return self.data


class FakeSDK:
    """messages.create 호출을 세고, 요청의 마지막 메시지를 되돌려주는 가짜 SDK. 응답 ID는 매번 다르다."""

    def __init__(self):
        self.requests = []
        self._ids = itertools.count()
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        last = kw["messages"][-1]["content"]
        return FakeMessage({
            "id": f"msg_{next(self._ids)}", "type": "message", "role": "assistant", "model": kw["model"],
            "content": [{"type": "text", "text": f"echo: {last}", "citations": None}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 3, "cache_read_input_tokens": None},
        })


def _conversation(client):
    a = client.create([{"role": "user", "content": "첫 질문"}], system="너는 QE다", tools=TOOLS)
    b = client.create([{"role": "user", "content": "첫 질문"},
                       {"role": "assistant", "content": a["content"]},
                       {"role": "user", "content": "다음"}], system="너는 QE다", tools=TOOLS)
    return [a, b]


@pytest.fixture
def recorded(tmp_path):
    path = tmp_path / "llm" / "s1.json"
    sdk = FakeSDK()
    client = LLMClient("record", Cassette.load(path, missing_ok=True), model=MODEL, sdk=sdk)
    responses = _conversation(client)
    return path, responses, sdk


@pytest.fixture
def no_api(monkeypatch):
    """API 키와 anthropic 패키지가 없는 환경 (CI와 같다)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)


def test_replay_returns_recorded_responses_without_api(recorded, no_api):
    path, responses, sdk = recorded
    assert len(sdk.requests) == 2
    client = LLMClient("replay", Cassette.load(path), model=MODEL)
    assert _conversation(client) == responses


def test_replay_miss_raises_and_names_the_difference(recorded, no_api):
    path, _, _ = recorded
    client = LLMClient("replay", Cassette.load(path), model=MODEL)
    client.create([{"role": "user", "content": "첫 질문"}], system="너는 QE다", tools=TOOLS)
    with pytest.raises(ReplayMissError) as e:
        client.create([{"role": "user", "content": "첫 질문"}], system="너는 품질 엔지니어다", tools=TOOLS)
    msg = str(e.value)
    assert "2번째 호출" in msg and "system" in msg and "record 모드로 다시 기록" in msg


def test_replay_miss_points_to_first_changed_message(recorded, no_api):
    path, responses, _ = recorded
    client = LLMClient("replay", Cassette.load(path), model=MODEL)
    with pytest.raises(ReplayMissError, match=r"messages\[2\]"):
        client.create([{"role": "user", "content": "첫 질문"},
                       {"role": "assistant", "content": responses[0]["content"]},
                       {"role": "user", "content": "다른 질문"}], system="너는 QE다", tools=TOOLS)


def test_replay_miss_on_other_model(recorded, no_api):
    path, _, _ = recorded
    client = LLMClient("replay", Cassette.load(path), model="other-model")
    with pytest.raises(ReplayMissError, match="model"):
        _conversation(client)


def test_cassette_is_deterministic_and_drops_run_specific_values(recorded, tmp_path):
    path, _, _ = recorded
    first = path.read_text()
    other = tmp_path / "again.json"
    _conversation(LLMClient("record", Cassette.load(other, missing_ok=True), model=MODEL, sdk=FakeSDK()))
    assert other.read_text() == first  # 응답 ID가 달라도 같은 파일
    data = json.loads(first)
    assert data["version"] == 1 and len(data["entries"]) == 2
    resp = next(iter(data["entries"].values()))["response"]
    assert "id" not in resp and "citations" not in resp["content"][0]
    assert resp["usage"] == {"input_tokens": 11, "output_tokens": 3}


def test_request_key_ignores_key_order_and_tuples():
    a = build_request(MODEL, [{"role": "user", "content": "x"}], tools=TOOLS)
    b = build_request(MODEL, ({"content": "x", "role": "user"},), tools=list(TOOLS))
    assert request_key(a) == request_key(b)
    assert request_key(build_request(MODEL, [{"role": "user", "content": "y"}])) != request_key(a)
    assert "system" not in a and "tools" not in build_request(MODEL, [], tools=[])


def test_live_mode_uses_sdk_without_cassette():
    sdk = FakeSDK()
    out = LLMClient("live", model=MODEL, sdk=sdk).create([{"role": "user", "content": "hi"}])
    assert out["content"][0]["text"] == "echo: hi" and len(sdk.requests) == 1
    assert set(sdk.requests[0]) == {"model", "messages", "max_tokens"}


def test_model_from_env_and_argument_checks(monkeypatch, tmp_path):
    monkeypatch.setenv("FABTRACE_LLM_MODEL", "env-model")
    assert LLMClient("live", sdk=FakeSDK()).model == "env-model"
    monkeypatch.delenv("FABTRACE_LLM_MODEL")
    with pytest.raises(ValueError, match="모델이 없음"):
        LLMClient("live", sdk=FakeSDK())
    with pytest.raises(ValueError, match="재생 기록"):
        LLMClient("replay", model=MODEL)
    with pytest.raises(ValueError, match="알 수 없는 모드"):
        LLMClient("cache", model=MODEL)
    with pytest.raises(FileNotFoundError):
        Cassette.load(tmp_path / "none.json")


def test_tracer_records_llm_calls_and_misses(recorded, no_api):
    path, _, _ = recorded
    tracer = Tracer()
    client = LLMClient("replay", Cassette.load(path), model=MODEL, tracer=tracer)
    _conversation(client)
    with pytest.raises(ReplayMissError):
        client.create([{"role": "user", "content": "없는 질문"}])
    assert tracer.count("llm") == 3
    ok, _, miss = tracer.events
    assert ok["usage"] == {"input_tokens": 11, "output_tokens": 3} and ok["mode"] == "replay"
    assert miss["response"] is None and miss["error"].startswith("ReplayMissError")


def test_normalize_response_accepts_dict():
    out = normalize_response({"content": [{"type": "text", "text": "a"}], "stop_reason": "end_turn",
                              "model": MODEL, "usage": {"input_tokens": 1, "output_tokens": 2}})
    assert out["usage"] == {"input_tokens": 1, "output_tokens": 2}


def test_request_matches_real_sdk_signature():
    """보내는 필드가 모두 설치된 anthropic SDK의 messages.create 인자다."""
    anthropic = pytest.importorskip("anthropic")
    import inspect

    from fabtrace.agent.llm import REQUEST_FIELDS
    params = inspect.signature(anthropic.Anthropic(api_key="x").messages.create).parameters
    assert set(REQUEST_FIELDS) <= set(params)


def test_tool_choice_is_sent_and_part_of_key():
    sdk = FakeSDK()
    client = LLMClient("live", model=MODEL, sdk=sdk)
    choice = {"type": "tool", "name": "commonality"}
    client.create([{"role": "user", "content": "x"}], tools=TOOLS, tool_choice=choice)
    assert sdk.requests[0]["tool_choice"] == choice
    a = build_request(MODEL, [{"role": "user", "content": "x"}], tools=TOOLS)
    b = build_request(MODEL, [{"role": "user", "content": "x"}], tools=TOOLS, tool_choice=choice)
    assert request_key(a) != request_key(b) and "tool_choice" not in a
