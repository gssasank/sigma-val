"""Thin, cache-first wrappers around the Anthropic and OpenAI SDKs.

Design rules for evaluation runs:

* **Disk cache first.** Every call is keyed on
  ``sha256(case_id | source_hash | arm | prompt_hash | model_snapshot)`` and written atomically
  (temp file + ``os.replace``), so reruns never repeat a paid call and a crash never leaves a
  half-written entry.
* **Explicit failure status.** A response that is not valid JSON, fails the schema, is
  refused, or errors comes back with ``status != "ok"`` and ``parsed is None``. Nothing is ever
  defaulted to a mid-scale score (v0.1 silently turned parse failures into 3/5).
* **Prompt caching.** Anthropic requests put ``cache_control: {"type": "ephemeral"}`` on the
  system block and on the source-document block; OpenAI requests put the system prompt and
  source first so automatic prefix caching applies.
* **No sampling parameters where rejected.** ``temperature`` is sent only to models known to
  accept it (current Claude models and OpenAI reasoning models return HTTP 400).
* **Fixed model identity.** No server-side model fallback is configured: a refusal is recorded
  as ``status == "refusal"`` instead of silently being answered by a different model.

Keys are read from ``.env`` via python-dotenv and are never logged or cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Status = Literal["ok", "parse_error", "schema_error", "refusal", "truncated", "api_error"]

# Models that still accept `temperature` on the Messages / Chat Completions APIs. Everything
# else gets no sampling parameters at all.
_ANTHROPIC_TEMPERATURE_OK = ("claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5",
                             "claude-opus-4-5", "claude-sonnet-4-5", "claude-3")
_OPENAI_NO_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def model_accepts_temperature(provider: str, model: str) -> bool:
    model = model.lower()
    if provider == "anthropic":
        return model.startswith(_ANTHROPIC_TEMPERATURE_OK)
    if provider == "openai":
        return not model.startswith(_OPENAI_NO_TEMPERATURE_PREFIXES)
    raise ValueError(f"unknown provider {provider!r}")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_key(case_id: str, source_hash: str, arm: str, prompt_hash: str,
              model_snapshot: str) -> str:
    """``sha256(case_id | source_hash | arm | prompt_hash | model_snapshot)``."""
    for part in (case_id, source_hash, arm, prompt_hash, model_snapshot):
        if "|" in part:
            raise ValueError(f"cache key part may not contain '|': {part!r}")
    return sha256_hex("|".join((case_id, source_hash, arm, prompt_hash, model_snapshot)))


class DiskCache:
    """One JSON file per key under ``root/<key[:2]>/<key>.json``; atomic writes."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("cache keys are sha256 hex digests")
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self.path(key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, key: str, value: dict[str, Any]) -> Path:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(value, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return p


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first JSON object from model text.

    Tries, in order: the whole text, fenced code blocks, then the first balanced ``{...}``
    span (string-aware). Returns ``(obj, None)`` on success or ``(None, reason)``. Never
    invents values.
    """
    candidates = [text.strip()]
    candidates += [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    span = _first_balanced_object(text)
    if span is not None:
        candidates.append(span)
    last_error = "no JSON object found"
    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError as exc:
            last_error = f"invalid JSON: {exc.msg} at pos {exc.pos}"
            continue
        if isinstance(obj, dict):
            return obj, None
        last_error = f"top-level JSON is {type(obj).__name__}, expected object"
    return None, last_error


def _first_balanced_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


@dataclass
class LLMResult:
    status: Status
    provider: str
    model: str
    text: str = ""
    parsed: dict[str, Any] | None = None
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    cache_key: str | None = None
    cache_hit: bool = False
    latency_s: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def finalize(result: LLMResult, schema: Any = None) -> LLMResult:
    """Parse ``result.text`` into ``result.parsed`` and set an explicit status."""
    if result.status != "ok":
        return result
    obj, err = extract_json(result.text)
    if obj is None:
        result.status, result.error = "parse_error", err
        return result
    if schema is not None:
        try:
            obj = schema.model_validate(obj).model_dump()
        except Exception as exc:  # pydantic.ValidationError
            result.status, result.error, result.parsed = "schema_error", str(exc), None
            return result
    result.parsed = obj
    return result


def load_env(dotenv_path: Path | str | None = None) -> None:
    """Load ``.env`` (searching upward from the CWD) without overriding the environment."""
    from dotenv import find_dotenv, load_dotenv

    path = str(dotenv_path) if dotenv_path else find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)


class _CachedClient:
    provider = ""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.cache = DiskCache(cache_dir) if cache_dir is not None else None

    def _cached(self, key: str | None) -> LLMResult | None:
        if self.cache is None or key is None:
            return None
        hit = self.cache.get(key)
        if hit is None:
            return None
        res = LLMResult(**hit)
        res.cache_hit = True
        return res

    def _store(self, key: str | None, res: LLMResult) -> None:
        # Only successful and content-bearing failures are cached; transport errors retry.
        if self.cache is not None and key is not None and res.status != "api_error":
            data = res.to_dict()
            data["cache_hit"] = False
            self.cache.put(key, data)


class AnthropicClient(_CachedClient):
    """Messages API wrapper with prompt caching and optional Message Batches helpers."""

    provider = "anthropic"

    def __init__(self, model: str, *, cache_dir: Path | str | None = None,
                 client: Any = None, max_tokens: int = 16_000,
                 effort: str | None = None) -> None:
        super().__init__(cache_dir)
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        if client is None:
            import anthropic

            load_env()
            client = anthropic.Anthropic()
        self.client = client

    def build_params(self, *, system: str, source: str, instructions: str,
                     temperature: float | None = None,
                     output_schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """Request parameters: cached system block, cached source block, then instructions."""
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": source, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": instructions},
                    ],
                }
            ],
        }
        if temperature is not None and model_accepts_temperature("anthropic", self.model):
            params["temperature"] = temperature
        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        if output_config:
            params["output_config"] = output_config
        return params

    @staticmethod
    def parse_message(message: Any, model: str) -> LLMResult:
        text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
        usage = message.usage.model_dump() if hasattr(message.usage, "model_dump") else {}
        stop = getattr(message, "stop_reason", None)
        status: Status = "ok"
        error = None
        if stop == "refusal":
            status, error = "refusal", str(getattr(message, "stop_details", None))
        elif stop == "max_tokens":
            status, error = "truncated", "stop_reason=max_tokens"
        return LLMResult(status=status, provider="anthropic", model=getattr(message, "model",
                         model), text=text, usage=usage, stop_reason=stop, error=error)

    def complete(self, *, system: str, source: str, instructions: str, key: str | None = None,
                 temperature: float | None = None, schema: Any = None,
                 output_schema: dict[str, Any] | None = None) -> LLMResult:
        if (hit := self._cached(key)) is not None:
            return hit
        params = self.build_params(system=system, source=source, instructions=instructions,
                                   temperature=temperature, output_schema=output_schema)
        t0 = time.perf_counter()
        try:
            message = self.client.messages.create(**params)
        except Exception as exc:  # anthropic.APIError and transport errors
            return LLMResult(status="api_error", provider="anthropic", model=self.model,
                             error=f"{type(exc).__name__}: {exc}", cache_key=key)
        res = finalize(self.parse_message(message, self.model), schema)
        res.cache_key, res.latency_s = key, time.perf_counter() - t0
        self._store(key, res)
        return res

    # -- Message Batches (50% price, asynchronous) ----------------------------------------

    def submit_batch(self, requests: Iterable[tuple[str, dict[str, Any]]]) -> str:
        """Submit ``(custom_id, params)`` pairs; returns the batch id."""
        batch = self.client.messages.batches.create(
            requests=[{"custom_id": cid, "params": params} for cid, params in requests]
        )
        return batch.id

    def batch_status(self, batch_id: str) -> str:
        return self.client.messages.batches.retrieve(batch_id).processing_status

    def batch_results(self, batch_id: str, schema: Any = None) -> dict[str, LLMResult]:
        """Results keyed by ``custom_id`` (batch results arrive in arbitrary order)."""
        out: dict[str, LLMResult] = {}
        for item in self.client.messages.batches.results(batch_id):
            if item.result.type == "succeeded":
                out[item.custom_id] = finalize(self.parse_message(item.result.message,
                                                                  self.model), schema)
            else:
                out[item.custom_id] = LLMResult(status="api_error", provider="anthropic",
                                                model=self.model,
                                                error=f"batch result {item.result.type}")
        return out


class OpenAIClient(_CachedClient):
    """Chat Completions wrapper. Static prefix (system, source) first for automatic caching."""

    provider = "openai"

    def __init__(self, model: str, *, cache_dir: Path | str | None = None, client: Any = None,
                 max_completion_tokens: int = 16_000,
                 reasoning_effort: str | None = None) -> None:
        super().__init__(cache_dir)
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        if client is None:
            import openai

            load_env()
            client = openai.OpenAI()
        self.client = client

    def build_params(self, *, system: str, source: str, instructions: str,
                     temperature: float | None = None, json_mode: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "max_completion_tokens": self.max_completion_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"{source}\n\n{instructions}"},
            ],
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        if temperature is not None and model_accepts_temperature("openai", self.model):
            params["temperature"] = temperature
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        return params

    @staticmethod
    def parse_completion(completion: Any, model: str) -> LLMResult:
        choice = completion.choices[0]
        text = choice.message.content or ""
        usage = completion.usage.model_dump() if getattr(completion, "usage", None) else {}
        status: Status = "ok"
        error = None
        if getattr(choice.message, "refusal", None):
            status, error = "refusal", choice.message.refusal
        elif choice.finish_reason == "length":
            status, error = "truncated", "finish_reason=length"
        return LLMResult(status=status, provider="openai", model=getattr(completion, "model",
                         model), text=text, usage=usage, stop_reason=choice.finish_reason,
                         error=error)

    def complete(self, *, system: str, source: str, instructions: str, key: str | None = None,
                 temperature: float | None = None, schema: Any = None) -> LLMResult:
        if (hit := self._cached(key)) is not None:
            return hit
        params = self.build_params(system=system, source=source, instructions=instructions,
                                   temperature=temperature)
        t0 = time.perf_counter()
        try:
            completion = self.client.chat.completions.create(**params)
        except Exception as exc:  # openai.APIError and transport errors
            return LLMResult(status="api_error", provider="openai", model=self.model,
                             error=f"{type(exc).__name__}: {exc}", cache_key=key)
        res = finalize(self.parse_completion(completion, self.model), schema)
        res.cache_key, res.latency_s = key, time.perf_counter() - t0
        self._store(key, res)
        return res

    # -- Batch API (JSONL upload) --------------------------------------------------------

    @staticmethod
    def batch_jsonl(requests: Iterable[tuple[str, dict[str, Any]]]) -> str:
        """JSONL body for the OpenAI Batch API (``/v1/chat/completions``)."""
        lines = [
            json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                        "body": params}, ensure_ascii=False)
            for cid, params in requests
        ]
        return "\n".join(lines) + "\n"

    def submit_batch(self, requests: Iterable[tuple[str, dict[str, Any]]]) -> str:
        payload = self.batch_jsonl(requests).encode("utf-8")
        file = self.client.files.create(file=("batch.jsonl", payload), purpose="batch")
        batch = self.client.batches.create(input_file_id=file.id,
                                           endpoint="/v1/chat/completions",
                                           completion_window="24h")
        return batch.id
