"""Offline tests for the Batch API runner (exact cache-key parity + retry handling)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from sigma_val.batch_runner import execute_model_jobs, prepare_job
from sigma_val.llm_client import AnthropicClient, OpenAIClient
from sigma_val.pipeline import Runner


def _fake_cfg(tmp_path):
    return {
        "paths": {"llm_cache": str(tmp_path / "cache")},
        "retries": {"transport": 1, "backoff_s": 0.0, "schema_or_validation": 2},
        "models_cfg": {
            "models": {
                "sonnet55": {
                    "provider": "anthropic",
                    "model": "claude-sonnet-5-5",
                    "params": {"effort": "low", "max_tokens": 32000},
                },
                "terra61": {
                    "provider": "openai",
                    "model": "gpt-6.1-terra",
                    "params": {"reasoning_effort": None, "max_output_tokens": 32000},
                },
            }
        },
    }


def test_prepare_job_matches_runner_cache_key(tmp_path):
    class FakeAnthropicSDK:
        def __init__(self):
            self.messages = SimpleNamespace(batches=self)
            self.calls = 0

        def create(self, *, requests):
            self.calls += 1
            self._reqs = requests
            return SimpleNamespace(id=f"mb_{self.calls}")

        def retrieve(self, batch_id):
            return SimpleNamespace(processing_status="ended", request_counts={"succeeded": 1})

        def results(self, batch_id):
            msg = SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"ok": true}')],
                usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 10, "output_tokens": 5}),
                stop_reason="end_turn",
                model="claude-sonnet-5-5",
            )
            return [
                SimpleNamespace(
                    custom_id=self._reqs[0]["custom_id"],
                    result=SimpleNamespace(type="succeeded", message=msg),
                )
            ]

    sdk = FakeAnthropicSDK()

    def factory(spec, **kwargs):
        return AnthropicClient(spec["model"], client=sdk, **kwargs)

    cfg = _fake_cfg(tmp_path)
    runner = Runner(cfg, client_factory=factory)
    req = {"system": "sys", "source": "doc", "instructions": "do it"}
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["ok"],
        "properties": {"ok": {"type": "boolean"}},
    }
    job = prepare_job(
        runner, "sonnet55", req, custom_id="j0", case_id="c1", arm="test",
        prompt_names=("GEN_SYSTEM",), output_schema=schema,
    )
    assert job is not None
    counts = execute_model_jobs(
        runner, "sonnet55", [job], stage_tag="test", state_dir=tmp_path / "batches",
        poll_s=0.0, sleep=lambda _: None,
    )
    assert counts["ok"] == 1
    # Calling Runner.call must hit DiskCache directly (zero live SDK calls)
    res = runner.call(
        "sonnet55", req, case_id="c1", arm="test",
        prompt_names=("GEN_SYSTEM",), output_schema=schema,
    )
    assert res.cache_hit is True
    assert res.ok and res.parsed == {"ok": True}
    # Second prepare_job sees cache hit and returns None
    assert prepare_job(
        runner, "sonnet55", req, custom_id="j0", case_id="c1", arm="test",
        prompt_names=("GEN_SYSTEM",), output_schema=schema,
    ) is None


def test_openai_batch_validation_retry_and_cache(tmp_path):
    class FakeOpenAISDK:
        def __init__(self):
            self.round = 0
            self.files = self
            self.batches = self
            self._payloads: dict[str, str] = {}

        def create(self, **kwargs):
            if "purpose" in kwargs:
                fid = f"file_{self.round}"
                self._payloads[fid] = kwargs["file"][1].read().decode("utf-8")
                return SimpleNamespace(id=fid)
            self.round += 1
            return SimpleNamespace(id=f"batch_{self.round}", status="in_progress")

        def retrieve(self, batch_id):
            return SimpleNamespace(
                id=batch_id, status="completed", output_file_id=f"out_{self.round}",
                error_file_id=None, request_counts={"completed": 1},
            )

        def content(self, file_id):
            # Round 1 fails validator; round 2 passes
            val = False if file_id == "out_1" else True
            body = {
                "id": "resp_1",
                "created_at": 1700000000,
                "error": None,
                "incomplete_details": None,
                "instructions": "sys",
                "metadata": {},
                "model": "gpt-6.1-terra",
                "object": "response",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({"ok": val}),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": False,
                "temperature": 1.0,
                "tool_choice": "auto",
                "tools": [],
                "top_p": 1.0,
                "status": "completed",
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 5,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 15,
                },
            }
            line = json.dumps({"custom_id": "o0", "response": {"status_code": 200, "body": body}})
            return SimpleNamespace(text=line + "\n")

    sdk = FakeOpenAISDK()

    def factory(spec, **kwargs):
        return OpenAIClient(spec["model"], client=sdk, **kwargs)

    cfg = _fake_cfg(tmp_path)
    runner = Runner(cfg, client_factory=factory)
    req = {"system": "sys", "source": "doc", "instructions": "do it"}
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["ok"],
        "properties": {"ok": {"type": "boolean"}},
    }
    job = prepare_job(
        runner, "terra61", req, custom_id="o0", case_id="c1", arm="test",
        prompt_names=("GEN_SYSTEM",), output_schema=schema,
        validator=lambda obj: [] if obj["ok"] else ["ok must be true"],
    )
    assert job is not None
    counts = execute_model_jobs(
        runner, "terra61", [job], stage_tag="test", state_dir=tmp_path / "batches",
        poll_s=0.0, sleep=lambda _: None,
    )
    assert counts["ok"] == 1
    assert counts["submitted"] == 2
    res = runner.call(
        "terra61", req, case_id="c1", arm="test",
        prompt_names=("GEN_SYSTEM",), output_schema=schema,
    )
    assert res.cache_hit is True
    assert res.ok and res.attempt == 2
