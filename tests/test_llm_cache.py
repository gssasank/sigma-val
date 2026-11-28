"""LLM client wrappers with fake SDK clients: caching, JSON status, request shape."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from sigma_val.llm_client import (
    AnthropicClient,
    DiskCache,
    OpenAIClient,
    cache_key,
    extract_json,
    model_accepts_temperature,
)

PARTS = ("1 Ontario v. Quon", "a" * 64, "original", "b" * 64, "claude-opus-5-5")


def test_cache_key_is_deterministic_and_sensitive_to_every_part():
    key = cache_key(*PARTS)
    assert key == cache_key(*PARTS) and len(key) == 64
    for i in range(len(PARTS)):
        changed = list(PARTS)
        changed[i] = changed[i] + "x"
        assert cache_key(*changed) != key
    with pytest.raises(ValueError):
        cache_key("a|b", *PARTS[1:])


def test_disk_cache_roundtrip_and_no_temp_files(tmp_path):
    cache = DiskCache(tmp_path)
    key = cache_key(*PARTS)
    assert cache.get(key) is None
    path = cache.put(key, {"status": "ok", "text": "héllo"})
    assert cache.get(key) == {"status": "ok", "text": "héllo"}
    assert path.name == f"{key}.json"
    assert not list(tmp_path.rglob(".tmp-*"))
    with pytest.raises(ValueError):
        cache.path("../escape")


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"score": 4}', {"score": 4}),
        ('Here you go:\n```json\n{"score": 2, "note": "a } brace"}\n```', {"score": 2,
                                                                         "note": "a } brace"}),
        ('preamble {"a": {"b": 1}} trailing', {"a": {"b": 1}}),
    ],
)
def test_extract_json_success(text, expected):
    obj, err = extract_json(text)
    assert obj == expected and err is None


@pytest.mark.parametrize("text", ["no json here", '{"score": 4', "[1, 2, 3]", ""])
def test_extract_json_failure_never_defaults(text):
    obj, err = extract_json(text)
    assert obj is None and err


def _anthropic_message(text, stop="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text",
                                                                              text=text)],
        usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 10, "output_tokens": 5}),
        stop_reason=stop,
        stop_details=None,
        model="claude-opus-5-5",
    )


class FakeAnthropic:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.calls.append(params)
        return self.replies.pop(0)


class Score(BaseModel):
    factual_accuracy: int
    completeness: int


def test_anthropic_request_shape_and_prompt_caching():
    fake = FakeAnthropic([_anthropic_message('{"factual_accuracy": 5, "completeness": 4}')])
    client = AnthropicClient("claude-opus-5-5", client=fake, effort="high")
    res = client.complete(system="SYS", source="SOURCE", instructions="Rate it.",
                          temperature=0.0, schema=Score)
    assert res.ok and res.parsed == {"factual_accuracy": 5, "completeness": 4}
    params = fake.calls[0]
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    first, second = params["messages"][0]["content"]
    assert first == {"type": "text", "text": "SOURCE", "cache_control": {"type": "ephemeral"}}
    assert second == {"type": "text", "text": "Rate it."}
    assert "temperature" not in params  # rejected by current Claude models
    assert params["output_config"] == {"effort": "high"}


def test_temperature_only_for_models_that_accept_it():
    assert not model_accepts_temperature("anthropic", "claude-opus-5-5")
    assert model_accepts_temperature("anthropic", "claude-haiku-4-5")
    assert not model_accepts_temperature("openai", "gpt-5.1")
    assert not model_accepts_temperature("openai", "o3-mini")
    assert model_accepts_temperature("openai", "gpt-4.1")
    fake = FakeAnthropic([_anthropic_message("{}")])
    AnthropicClient("claude-haiku-4-5", client=fake).complete(
        system="s", source="d", instructions="i", temperature=0.0)
    assert fake.calls[0]["temperature"] == 0.0


def test_parse_and_schema_failures_are_explicit(tmp_path):
    fake = FakeAnthropic([
        _anthropic_message("I would rate this a 4 out of 5."),
        _anthropic_message('{"factual_accuracy": "high"}'),
    ])
    client = AnthropicClient("claude-opus-5-5", client=fake, cache_dir=tmp_path)
    bad = client.complete(system="s", source="d", instructions="i", schema=Score,
                          key=cache_key(*PARTS))
    assert bad.status == "parse_error" and bad.parsed is None
    wrong = client.complete(system="s", source="d", instructions="i2", schema=Score)
    assert wrong.status == "schema_error" and wrong.parsed is None


def test_refusal_and_truncation_status():
    fake = FakeAnthropic([_anthropic_message("", stop="refusal"),
                          _anthropic_message('{"a": 1', stop="max_tokens")])
    client = AnthropicClient("claude-opus-5-5", client=fake)
    assert client.complete(system="s", source="d", instructions="i").status == "refusal"
    assert client.complete(system="s", source="d", instructions="i").status == "truncated"


def test_disk_cache_prevents_second_call(tmp_path):
    fake = FakeAnthropic([_anthropic_message('{"factual_accuracy": 5, "completeness": 5}')])
    client = AnthropicClient("claude-opus-5-5", client=fake, cache_dir=tmp_path)
    key = cache_key(*PARTS)
    first = client.complete(system="s", source="d", instructions="i", key=key)
    second = client.complete(system="s", source="d", instructions="i", key=key)
    assert len(fake.calls) == 1
    assert not first.cache_hit and second.cache_hit
    assert second.parsed == first.parsed


def test_api_error_is_not_cached(tmp_path):
    class Boom:
        messages = SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(
            RuntimeError("503")))

    client = AnthropicClient("claude-opus-5-5", client=Boom(), cache_dir=tmp_path)
    res = client.complete(system="s", source="d", instructions="i", key=cache_key(*PARTS))
    assert res.status == "api_error" and "503" in res.error
    assert not list(tmp_path.rglob("*.json"))


def test_openai_prefix_first_and_no_temperature_for_reasoning_models():
    calls = []

    def create(**params):
        calls.append(params)
        msg = SimpleNamespace(content='{"ok": true}', refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=None, model="gpt-5.1")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = OpenAIClient("gpt-5.1", client=fake)
    res = client.complete(system="SYS", source="SOURCE", instructions="Q", temperature=0.0)
    assert res.ok and res.parsed == {"ok": True}
    params = calls[0]
    assert "temperature" not in params
    assert params["messages"][0] == {"role": "system", "content": "SYS"}
    assert params["messages"][1]["content"].startswith("SOURCE")
    jsonl = OpenAIClient.batch_jsonl([("c1", params)])
    assert jsonl.count("\n") == 1 and '"custom_id": "c1"' in jsonl
