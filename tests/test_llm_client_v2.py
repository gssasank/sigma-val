"""G2 API contract for the Anthropic Messages and OpenAI Responses wrappers (fake SDKs)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sigma_val.llm_client import (
    AnthropicClient,
    OpenAIClient,
    cache_key,
    cached_input_tokens,
    check_never_send,
    make_client,
    model_matches,
    validate_json_schema,
)

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer"],
          "properties": {"answer": {"type": ["string", "null"]}}}
KEY = cache_key("case", "a" * 64, "probe:B", "b" * 64, "claude-opus-5-5")


def _usage(**kw):
    base = {"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0}
    base.update(kw)
    return SimpleNamespace(model_dump=lambda: dict(base))


def _msg(text, *, stop="end_turn", model="claude-opus-5-5", **usage):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""),
                 SimpleNamespace(type="text", text=text)],
        usage=_usage(**usage), stop_reason=stop, stop_details=None, model=model)


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeAnthropic:
    def __init__(self, replies):
        self.replies = list(replies)
        self.created, self.streamed = [], []
        self.messages = SimpleNamespace(create=self._create, stream=self._stream)

    def _next(self):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def _create(self, **params):
        self.created.append(params)
        return self._next()

    def _stream(self, **params):
        self.streamed.append(params)
        return FakeStream(self._next())


def _client(fake, **kw):
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("max_tokens", 4000)  # below the 16k streaming threshold
    return AnthropicClient(kw.pop("model", "claude-opus-5-5"), client=fake, **kw)


def test_anthropic_request_shape_output_config_and_caching():
    fake = FakeAnthropic([_msg('{"answer": "Ford"}')])
    c = _client(fake, effort="medium", thinking="adaptive", max_tokens=4000)
    res = c.complete(system="SYS", source="DOC", instructions="Q", output_schema=SCHEMA)
    assert res.ok and res.parsed == {"answer": "Ford"}
    p = fake.created[0]
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["messages"][0]["content"][0] == {"type": "text", "text": "DOC",
                                              "cache_control": {"type": "ephemeral"}}
    assert p["thinking"] == {"type": "adaptive"}
    assert p["output_config"] == {"effort": "medium",
                                  "format": {"type": "json_schema", "schema": SCHEMA}}
    for forbidden in ("temperature", "top_p", "top_k", "fallbacks"):
        assert forbidden not in p
    assert res.request_sha256 and len(res.request_sha256) == 64


def test_anthropic_streams_at_or_above_16000_tokens():
    fake = FakeAnthropic([_msg("plain"), _msg("plain")])
    _client(fake, max_tokens=32000).complete(system="s", instructions="i", parse_json=False)
    _client(fake, max_tokens=4000).complete(system="s", instructions="i", parse_json=False)
    assert len(fake.streamed) == 1 and len(fake.created) == 1
    assert fake.streamed[0]["max_tokens"] == 32000


def test_haiku45_rejects_effort_and_thinking():
    with pytest.raises(ValueError):
        AnthropicClient("claude-haiku-4-5-20251001", client=object(), effort="low")
    c = AnthropicClient("claude-haiku-4-5-20251001", client=FakeAnthropic([]), max_tokens=4000)
    p = c.build_params(system="s", instructions="i", source="d")
    assert "output_config" not in p and "thinking" not in p


def test_plain_text_mode_does_not_parse():
    fake = FakeAnthropic([_msg("A summary, not JSON.")])
    res = _client(fake).complete(system="s", source="d", instructions="i", parse_json=False)
    assert res.ok and res.text == "A summary, not JSON." and res.parsed is None


def test_model_substitution_is_never_accepted():
    fake = FakeAnthropic([_msg('{"answer": "x"}', model="claude-opus-4-8")])
    res = _client(fake).complete(system="s", instructions="i", output_schema=SCHEMA)
    assert res.status == "model_mismatch" and res.parsed is None
    assert model_matches("gpt-6.2-sol", "gpt-6.2-sol-2026-10-01")
    assert not model_matches("gpt-6.2-sol", "gpt-6.2-sol-mini")
    assert not model_matches("claude-sonnet-4-6", None)


def test_usage_and_cache_tokens_recorded():
    fake = FakeAnthropic([_msg('{"answer": null}', cache_read_input_tokens=5000,
                               cache_creation_input_tokens=0)])
    res = _client(fake).complete(system="s", instructions="i", output_schema=SCHEMA)
    assert res.usage["cache_read_input_tokens"] == 5000
    assert cached_input_tokens(res) == 5000
    assert res.stop_reason == "end_turn" and res.latency_s is not None and res.attempt == 1


def test_transport_retry_then_success_and_attempt_log():
    class RateLimit(Exception):
        status_code = 429

    fake = FakeAnthropic([RateLimit("slow down"), _msg('{"answer": "a"}')])
    slept = []
    res = _client(fake, sleep=slept.append).complete(system="s", instructions="i",
                                                      output_schema=SCHEMA)
    assert res.ok and res.attempt == 2 and len(slept) == 1
    assert [a["status"] for a in res.attempts] == ["api_error", "ok"]


def test_non_retryable_error_is_api_error_and_not_cached(tmp_path):
    class BadRequest(Exception):
        status_code = 400

    fake = FakeAnthropic([BadRequest("bad")])
    res = _client(fake, cache_dir=tmp_path).complete(system="s", instructions="i", key=KEY)
    assert res.status == "api_error" and res.attempt == 1
    assert not list(tmp_path.rglob("*.json"))


def test_validation_retry_identical_request_then_failure_kept():
    fake = FakeAnthropic([_msg('{"answer": "bad"}')] * 3)
    res = _client(fake).complete(system="s", instructions="i", output_schema=SCHEMA,
                                 validator=lambda o: ["nope"] if o["answer"] == "bad" else [],
                                 max_validation_retries=2)
    assert res.status == "validation_error" and res.attempt == 3
    assert len({str(p) for p in fake.created}) == 1  # identical request each time
    assert res.attempts[-1]["parsed"] == {"answer": "bad"}


def test_schema_error_is_explicit():
    fake = FakeAnthropic([_msg('{"answer": 3}')])
    res = _client(fake).complete(system="s", instructions="i", output_schema=SCHEMA)
    assert res.status == "schema_error" and res.parsed is None


def test_refusal_and_truncation():
    fake = FakeAnthropic([_msg("", stop="refusal"), _msg('{"a"', stop="max_tokens")])
    c = _client(fake)
    assert c.complete(system="s", instructions="i").status == "refusal"
    assert c.complete(system="s", instructions="i2").status == "truncated"


def test_cache_key_includes_request_hash_so_plain_and_structured_never_collide(tmp_path):
    fake = FakeAnthropic([_msg("plain text"), _msg('{"answer": "x"}')])
    c = _client(fake, cache_dir=tmp_path)
    a = c.complete(system="s", source="d", instructions="i", key=KEY, parse_json=False)
    b = c.complete(system="s", source="d", instructions="i", key=KEY, output_schema=SCHEMA)
    assert a.cache_key != b.cache_key and len(fake.created) == 2
    again = c.complete(system="s", source="d", instructions="i", key=KEY, output_schema=SCHEMA)
    assert again.cache_hit and len(fake.created) == 2


def test_never_send_guard():
    with pytest.raises(ValueError):
        check_never_send({"model": "m", "temperature": 0.0})
    with pytest.raises(ValueError):
        check_never_send({"model": "m", "output_config": {"fallbacks": "default"}})
    check_never_send({"model": "m", "messages": [{"content": "temperature top_p"}]})
    with pytest.raises(ValueError):
        make_client({"provider": "anthropic", "model": "m", "params": {"temperature": 0}},
                    client=object())


# -- OpenAI Responses -----------------------------------------------------------------


def _response(text='{"answer": "Ford"}', *, status="completed", model="gpt-5.5-2026-04-23",
              refusal=None, incomplete=None, cached=0):
    content = [SimpleNamespace(type="output_text", text=text)]
    if refusal:
        content = [SimpleNamespace(type="refusal", refusal=refusal)]
    usage = {"input_tokens": 2000, "output_tokens": 10,
             "input_tokens_details": {"cached_tokens": cached}}
    return SimpleNamespace(
        output_text=None if refusal else text,
        output=[SimpleNamespace(type="reasoning"), SimpleNamespace(type="message",
                                                                   content=content)],
        usage=SimpleNamespace(model_dump=lambda: usage), status=status, model=model,
        incomplete_details=incomplete)


class FakeOpenAI:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.calls.append(params)
        return self.replies.pop(0)


def test_openai_responses_request_shape():
    fake = FakeOpenAI([_response()])
    c = OpenAIClient("gpt-5.5-2026-04-23", client=fake, max_output_tokens=32000,
                     reasoning_effort="default")
    res = c.complete(system="SYS", source="DOC", instructions="Q", output_schema=SCHEMA,
                     schema_name="answer")
    assert res.ok and res.parsed == {"answer": "Ford"}
    p = fake.calls[0]
    assert p["instructions"] == "SYS"
    assert p["input"][0]["content"][0] == {"type": "input_text", "text": "DOC"}
    assert p["input"][0]["content"][1] == {"type": "input_text", "text": "Q"}
    assert p["max_output_tokens"] == 32000
    assert p["truncation"] == "disabled" and p["store"] is False
    assert p["text"] == {"format": {"type": "json_schema", "name": "answer", "strict": True,
                                    "schema": SCHEMA}}
    assert "reasoning" not in p  # vendor default: omitted, never "default"/"none"
    for forbidden in ("temperature", "top_p", "messages", "response_format"):
        assert forbidden not in p


def test_openai_reasoning_none_is_omitted_and_explicit_effort_is_sent():
    assert "reasoning" not in OpenAIClient("gpt-6.2-sol", client=FakeOpenAI([]),
                                           reasoning_effort="none").build_params(
        system="s", instructions="i")
    p = OpenAIClient("gpt-6.2-sol", client=FakeOpenAI([]), reasoning_effort="high") \
        .build_params(system="s", instructions="i")
    assert p["reasoning"] == {"effort": "high"}


def test_openai_cached_tokens_refusal_and_incomplete():
    fake = FakeOpenAI([
        _response(cached=1536),
        _response(refusal="I can't help with that."),
        _response(status="incomplete", incomplete={"reason": "max_output_tokens"}),
        _response(status="incomplete", incomplete={"reason": "content_filter"}),
    ])
    c = OpenAIClient("gpt-5.5-2026-04-23", client=fake)
    ok = c.complete(system="s", instructions="a", output_schema=SCHEMA)
    assert ok.ok and cached_input_tokens(ok) == 1536
    assert c.complete(system="s", instructions="b").status == "refusal"
    assert c.complete(system="s", instructions="c").status == "truncated"
    assert c.complete(system="s", instructions="d").status == "incomplete"


def test_openai_model_mismatch():
    fake = FakeOpenAI([_response(model="gpt-5.4-mini-2026-03-17")])
    res = OpenAIClient("gpt-5.5-2026-04-23", client=fake).complete(
        system="s", instructions="i", output_schema=SCHEMA)
    assert res.status == "model_mismatch"


def test_validate_json_schema_subset():
    schema = {"type": "object", "additionalProperties": False, "required": ["a", "b"],
              "properties": {"a": {"type": "string", "enum": ["x", "y"]},
                             "b": {"type": "array", "items": {"type": ["boolean", "null"]}}}}
    assert validate_json_schema({"a": "x", "b": [True, None]}, schema) == []
    errs = validate_json_schema({"a": "z", "b": [1], "c": 0}, schema)
    assert any("enum" in e for e in errs) and any("unexpected" in e for e in errs)
    assert any("expected" in e for e in errs)
