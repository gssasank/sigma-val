"""Cache-first wrappers around the Anthropic Messages API and the OpenAI Responses API.

API contract (preregistered, ``prereg-v1.0``):

* **No sampling parameters.** ``temperature``, ``top_p``, ``top_k`` and server-side refusal
  ``fallbacks`` are never sent (:data:`NEVER_SEND`); every request is checked before it leaves.
  Every response must come from the named model: a returned ``model`` that does not match the
  requested ID gives ``status == "model_mismatch"`` and is never accepted.
* **Anthropic.** ``effort`` and the strict output ``format`` are nested under
  ``output_config``; ``thinking={"type": "adaptive"}`` is sent only where configured (never on
  Haiku 4.5, where ``effort`` is also omitted). Calls with ``max_tokens >=
  stream_threshold`` (16,000) are streamed and collected with ``get_final_message()``. The
  system block and the source-document block carry ``cache_control`` breakpoints.
* **OpenAI.** Responses API only: ``instructions=system``, ``input`` with the source document
  first (automatic prefix caching), ``max_output_tokens``, ``truncation="disabled"``,
  ``store=False`` and, for structured calls, ``text.format`` = strict ``json_schema``.
  ``reasoning`` is omitted entirely for the vendor default.
* **Explicit retries.** SDK-internal retries are disabled; this module retries transport,
  rate-limit and 5xx failures up to ``max_transport_retries`` times with exponential backoff,
  and parse / schema / validator failures up to ``max_validation_retries`` times (identical
  request). Every attempt is logged in ``attempts``.
* **Disk cache.** Keys are ``sha256(case_id | source_hash | arm | prompt_hash | model_snapshot
  | request_sha256)``; including the request hash means plain-text and structured calls (or
  any parameter change) can never collide. Transport failures are never cached.

Keys are read from ``.env`` via python-dotenv and are never logged or cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Status = Literal[
    "ok", "parse_error", "schema_error", "validation_error", "refusal", "truncated",
    "incomplete", "api_error", "model_mismatch",
]
RETRYABLE_CONTENT_STATUSES = ("parse_error", "schema_error", "validation_error")
NEVER_SEND = frozenset({"temperature", "top_p", "top_k", "fallbacks"})
STREAM_THRESHOLD = 16_000
_FORBIDDEN_REASONING = {"default", "none", ""}
# Shared per-provider in-flight request limits (released before retry backoff sleep).
_PROVIDER_SEMAPHORES: dict[str, threading.Semaphore] = {
    "anthropic": threading.Semaphore(4),
    "openai": threading.Semaphore(6),
}


def _retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def request_sha256(params: dict[str, Any]) -> str:
    """SHA256 of the canonical JSON serialisation of the full request parameters."""
    return sha256_hex(canonical_json(params))


def check_never_send(params: dict[str, Any]) -> None:
    """Raise if a forbidden sampling / fallback parameter is present anywhere in ``params``."""

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in NEVER_SEND:
                    raise ValueError(f"forbidden request parameter {path}{k!r}")
                if k not in {"text", "content", "instructions", "system"} or isinstance(v, dict):
                    walk(v, f"{path}{k}.")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}{i}.")

    walk({k: v for k, v in params.items() if k not in {"messages", "input"}}, "")


def cache_key(case_id: str, source_hash: str, arm: str, prompt_hash: str,
              model_snapshot: str, request_hash: str | None = None) -> str:
    """``sha256(case_id | source_hash | arm | prompt_hash | model_snapshot [| request_hash])``."""
    parts = [case_id, source_hash, arm, prompt_hash, model_snapshot]
    if request_hash is not None:
        parts.append(request_hash)
    for part in parts:
        if "|" in part:
            raise ValueError(f"cache key part may not contain '|': {part!r}")
    return sha256_hex("|".join(parts))


def model_matches(requested: str, returned: str | None) -> bool:
    """True when ``returned`` is the requested ID or a dated snapshot of it."""
    if not returned:
        return False
    if returned == requested:
        return True
    return bool(re.fullmatch(re.escape(requested) + r"-\d{4}-?\d{2}-?\d{2}", returned))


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
# JSON extraction and strict-schema validation
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first JSON object from model text; never invents values."""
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


_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate_json_schema(obj: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate ``obj`` against the strict JSON-schema subset used by the study prompts.

    Supports ``type`` (string or list), ``enum``, ``properties``, ``required``,
    ``additionalProperties: false`` and ``items``. Returns a list of error strings.
    """
    errors: list[str] = []
    if "anyOf" in schema:
        branch_errors = [validate_json_schema(obj, sub, path) for sub in schema["anyOf"]]
        if not any(not errs for errs in branch_errors):
            return [f"{path}: failed all anyOf branches"]
    types = schema.get("type")
    if types is not None:
        tlist = [types] if isinstance(types, str) else list(types)
        if not any(_JSON_TYPES[t](obj) for t in tlist):
            return [f"{path}: expected {tlist}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errors.append(f"{path}: {obj!r} not in enum")
    if isinstance(obj, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in obj:
                errors.append(f"{path}: missing required {req!r}")
        if schema.get("additionalProperties") is False:
            for k in obj:
                if k not in props:
                    errors.append(f"{path}: unexpected property {k!r}")
        for k, sub in props.items():
            if k in obj:
                errors += validate_json_schema(obj[k], sub, f"{path}.{k}")
    if isinstance(obj, list) and "items" in schema:
        for i, item in enumerate(obj):
            errors += validate_json_schema(item, schema["items"], f"{path}[{i}]")
    return errors


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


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
    returned_model: str | None = None
    request_sha256: str | None = None
    cache_key: str | None = None
    cache_hit: bool = False
    latency_s: float | None = None
    attempt: int = 1
    attempts: list[dict[str, Any]] = field(default_factory=list)
    incomplete_details: Any = None
    refusal: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Validator = Callable[[dict[str, Any]], list[str]]


def finalize(result: LLMResult, *, parse_json: bool = True,
             output_schema: dict[str, Any] | None = None, schema: Any = None,
             validator: Validator | None = None) -> LLMResult:
    """Parse ``result.text`` (when ``parse_json``) and set an explicit status.

    ``output_schema`` is a JSON schema dict; ``schema`` an optional pydantic model;
    ``validator`` returns a list of semantic errors (empty when valid).
    """
    if result.status != "ok" or not parse_json:
        return result
    obj, err = extract_json(result.text)
    if obj is None:
        result.status, result.error = "parse_error", err
        return result
    if output_schema is not None:
        errs = validate_json_schema(obj, output_schema)
        if errs:
            result.status, result.error = "schema_error", "; ".join(errs[:10])
            return result
    if schema is not None:
        try:
            obj = schema.model_validate(obj).model_dump()
        except Exception as exc:  # pydantic.ValidationError
            result.status, result.error = "schema_error", str(exc)
            return result
    if validator is not None:
        errs = validator(obj)
        if errs:
            result.status, result.error = "validation_error", "; ".join(errs[:10])
            result.parsed = obj  # kept for raw-vs-validated sensitivity; status is not ok
            return result
    result.parsed = obj
    return result


def load_env(dotenv_path: Path | str | None = None) -> None:
    """Load ``.env`` (searching upward from the CWD) without overriding the environment."""
    from dotenv import find_dotenv, load_dotenv

    path = str(dotenv_path) if dotenv_path else find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)


def is_retryable_transport(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    name = type(exc).__name__
    return any(s in name for s in ("Connection", "Timeout", "RateLimit", "InternalServer",
                                   "Overloaded", "ServiceUnavailable"))


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


class _BaseClient:
    provider = ""

    def __init__(self, model: str, *, cache_dir: Path | str | None = None,
                 max_transport_retries: int = 2, backoff_s: float = 2.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.model = model
        self.cache = DiskCache(cache_dir) if cache_dir is not None else None
        self.max_transport_retries = max_transport_retries
        self.backoff_s = backoff_s
        self.sleep = sleep

    # subclasses implement
    def build_params(self, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def _send(self, params: dict[str, Any]) -> Any:  # pragma: no cover
        raise NotImplementedError

    def parse_response(self, raw: Any) -> LLMResult:  # pragma: no cover
        raise NotImplementedError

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
        if self.cache is not None and key is not None and res.status != "api_error":
            data = res.to_dict()
            data["cache_hit"] = False
            self.cache.put(key, data)

    def complete(
        self,
        *,
        system: str,
        instructions: str,
        source: str | None = None,
        key: str | None = None,
        output_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        parse_json: bool = True,
        schema: Any = None,
        validator: Validator | None = None,
        max_validation_retries: int = 0,
        cache_routing_key: str | None = None,
    ) -> LLMResult:
        """Send one request (with retries) and return a cached or fresh :class:`LLMResult`.

        ``key`` is a cache key from :func:`cache_key` *without* the request hash; the request
        hash is appended automatically so that any parameter or schema change misses.
        """
        params = self.build_params(system=system, source=source, instructions=instructions,
                                   output_schema=output_schema, schema_name=schema_name,
                                   cache_routing_key=cache_routing_key)
        check_never_send(params)
        req_hash = request_sha256(params)
        full_key = sha256_hex(f"{key}|{req_hash}") if key is not None else None
        if (hit := self._cached(full_key)) is not None:
            return hit

        attempts: list[dict[str, Any]] = []
        transport_left = self.max_transport_retries
        content_left = max_validation_retries
        attempt = 0
        sem = _PROVIDER_SEMAPHORES.get(self.provider)
        while True:
            attempt += 1
            t0 = time.perf_counter()
            try:
                if sem is not None:
                    with sem:
                        raw = self._send(params)
                else:
                    raw = self._send(params)
            except Exception as exc:  # SDK APIError and transport errors
                err = f"{type(exc).__name__}: {exc}"
                retry = is_retryable_transport(exc) and transport_left > 0
                attempts.append({"attempt": attempt, "status": "api_error", "error": err[:500],
                                 "retried": retry})
                if retry:
                    transport_left -= 1
                    base = self.backoff_s * 2 ** (self.max_transport_retries - transport_left - 1)
                    ra = _retry_after_seconds(exc)
                    delay = max(ra, base) if ra is not None else base * random.uniform(0.5, 1.5)
                    self.sleep(delay)
                    continue
                return LLMResult(status="api_error", provider=self.provider, model=self.model,
                                 error=err, request_sha256=req_hash, cache_key=full_key,
                                 attempt=attempt, attempts=attempts)
            res = self.parse_response(raw)
            res.latency_s = time.perf_counter() - t0
            if res.status == "ok" and not model_matches(self.model, res.returned_model):
                res.status = "model_mismatch"
                res.error = f"requested {self.model!r}, returned {res.returned_model!r}"
            res = finalize(res, parse_json=parse_json, output_schema=output_schema,
                           schema=schema, validator=validator)
            retry = res.status in RETRYABLE_CONTENT_STATUSES and content_left > 0
            attempts.append({"attempt": attempt, "status": res.status, "error": res.error,
                             "retried": retry,
                             "parsed": res.parsed if res.status == "validation_error" else None,
                             "usage": res.usage})
            if retry:
                content_left -= 1
                continue
            res.request_sha256, res.cache_key = req_hash, full_key
            res.attempt, res.attempts = attempt, attempts
            self._store(full_key, res)
            return res


class AnthropicClient(_BaseClient):
    """Messages API wrapper: cached system + source blocks, ``output_config``, streaming."""

    provider = "anthropic"

    def __init__(self, model: str, *, cache_dir: Path | str | None = None, client: Any = None,
                 max_tokens: int = 16_000, effort: str | None = None,
                 thinking: str | dict[str, Any] | None = None,
                 stream_threshold: int = STREAM_THRESHOLD, **kwargs: Any) -> None:
        super().__init__(model, cache_dir=cache_dir, **kwargs)
        self.max_tokens = max_tokens
        self.effort = effort
        if isinstance(thinking, str):
            thinking = {"type": thinking}
        if thinking is not None and thinking.get("type") != "adaptive":
            raise ValueError("only adaptive thinking is used in this study")
        if model.startswith("claude-haiku-4-5") and (effort or thinking):
            raise ValueError("Haiku 4.5 takes neither effort nor adaptive thinking")
        self.thinking = thinking
        self.stream_threshold = stream_threshold
        if client is None:
            import anthropic

            load_env()
            client = anthropic.Anthropic(max_retries=0, timeout=900.0)
        self.client = client

    @property
    def streams(self) -> bool:
        return self.max_tokens >= self.stream_threshold

    def build_params(self, *, system: str, instructions: str, source: str | None = None,
                     output_schema: dict[str, Any] | None = None, schema_name: str = "response",
                     cache_routing_key: str | None = None) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        if source:
            content.append({"type": "text", "text": source,
                            "cache_control": {"type": "ephemeral"}})
        content.append({"type": "text", "text": instructions})
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
        }
        if self.thinking is not None:
            params["thinking"] = dict(self.thinking)
        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": output_schema}
        if output_config:
            params["output_config"] = output_config
        return params

    def _send(self, params: dict[str, Any]) -> Any:
        if self.streams:
            with self.client.messages.stream(**params) as stream:
                return stream.get_final_message()
        return self.client.messages.create(**params)

    def parse_response(self, message: Any) -> LLMResult:
        text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
        usage = message.usage.model_dump() if hasattr(message.usage, "model_dump") else {}
        stop = getattr(message, "stop_reason", None)
        status: Status = "ok"
        error = refusal = None
        if stop == "refusal":
            details = getattr(message, "stop_details", None)
            status, refusal = "refusal", str(details)
            error = f"stop_reason=refusal {details}"
        elif stop == "max_tokens":
            status, error = "truncated", "stop_reason=max_tokens"
        returned = getattr(message, "model", None)
        return LLMResult(status=status, provider="anthropic", model=self.model, text=text,
                         usage=usage, stop_reason=stop, error=error, returned_model=returned,
                         refusal=refusal)

    def count_tokens(self, *, system: str, instructions: str, source: str | None = None,
                     output_schema: dict[str, Any] | None = None) -> int:
        params = self.build_params(system=system, source=source, instructions=instructions,
                                   output_schema=output_schema)
        params.pop("max_tokens")
        return int(self.client.messages.count_tokens(**params).input_tokens)


class OpenAIClient(_BaseClient):
    """Responses API wrapper. Source document first in ``input`` for automatic prefix caching."""

    provider = "openai"

    def __init__(self, model: str, *, cache_dir: Path | str | None = None, client: Any = None,
                 max_output_tokens: int = 16_000, reasoning_effort: str | None = None,
                 **kwargs: Any) -> None:
        super().__init__(model, cache_dir=cache_dir, **kwargs)
        self.max_output_tokens = max_output_tokens
        if reasoning_effort is not None and reasoning_effort.strip().lower() in \
                _FORBIDDEN_REASONING:
            reasoning_effort = None  # vendor default: omit `reasoning` entirely
        self.reasoning_effort = reasoning_effort
        if client is None:
            import openai

            load_env()
            client = openai.OpenAI(max_retries=0, timeout=900.0)
        self.client = client

    def build_params(self, *, system: str, instructions: str, source: str | None = None,
                     output_schema: dict[str, Any] | None = None, schema_name: str = "response",
                     cache_routing_key: str | None = None) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        if source:
            content.append({"type": "input_text", "text": source})
        content.append({"type": "input_text", "text": instructions})
        params: dict[str, Any] = {
            "model": self.model,
            "instructions": system,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": self.max_output_tokens,
            "truncation": "disabled",
            "store": False,
        }
        if output_schema is not None:
            params["text"] = {"format": {"type": "json_schema", "name": schema_name,
                                         "strict": True, "schema": output_schema}}
        if self.reasoning_effort is not None:
            params["reasoning"] = {"effort": self.reasoning_effort}
        if cache_routing_key:
            params["prompt_cache_key"] = cache_routing_key
        return params

    def _send(self, params: dict[str, Any]) -> Any:
        return self.client.responses.create(**params)

    def parse_response(self, response: Any) -> LLMResult:
        text = getattr(response, "output_text", None)
        refusal = None
        parts: list[str] = []
        for item in getattr(response, "output", None) or []:
            if getattr(item, "type", None) != "message":
                continue
            for c in getattr(item, "content", None) or []:
                ctype = getattr(c, "type", None)
                if ctype == "output_text":
                    parts.append(c.text)
                elif ctype == "refusal":
                    refusal = getattr(c, "refusal", "") or "refusal"
        if text is None:
            text = "".join(parts)
        usage_obj = getattr(response, "usage", None)
        usage = usage_obj.model_dump() if hasattr(usage_obj, "model_dump") else {}
        resp_status = getattr(response, "status", "completed")
        incomplete = getattr(response, "incomplete_details", None)
        if hasattr(incomplete, "model_dump"):
            incomplete = incomplete.model_dump()
        status: Status = "ok"
        error = None
        if refusal is not None:
            status, error = "refusal", refusal
        elif resp_status == "incomplete":
            reason = (incomplete or {}).get("reason") if isinstance(incomplete, dict) else None
            status = "truncated" if reason == "max_output_tokens" else "incomplete"
            error = f"status=incomplete reason={reason}"
        elif resp_status not in (None, "completed"):
            status, error = "api_error", f"status={resp_status} {getattr(response, 'error', '')}"
        return LLMResult(status=status, provider="openai", model=self.model, text=text or "",
                         usage=usage, stop_reason=resp_status, error=error,
                         returned_model=getattr(response, "model", None),
                         incomplete_details=incomplete, refusal=refusal)


def cached_input_tokens(res: LLMResult | dict[str, Any]) -> int:
    """Cache-read input tokens from either provider's usage block."""
    usage = res.usage if isinstance(res, LLMResult) else res.get("usage", {})
    if not usage:
        return 0
    if "cache_read_input_tokens" in usage:
        return int(usage.get("cache_read_input_tokens") or 0)
    details = usage.get("input_tokens_details") or {}
    return int(details.get("cached_tokens") or 0)


def cache_write_input_tokens(res: LLMResult | dict[str, Any]) -> int:
    """Cache-write input tokens from either provider's usage block.

    Anthropic reports ``cache_creation_input_tokens``; the OpenAI Responses API reports
    ``input_tokens_details.cache_write_tokens`` (split by TTL in
    ``cache_write_tokens_details``).
    """
    usage = res.usage if isinstance(res, LLMResult) else res.get("usage", {})
    if not usage:
        return 0
    if "cache_creation_input_tokens" in usage:
        return int(usage.get("cache_creation_input_tokens") or 0)
    details = usage.get("input_tokens_details") or {}
    return int(details.get("cache_write_tokens") or 0)


def total_input_tokens(res: LLMResult | dict[str, Any]) -> int:
    usage = res.usage if isinstance(res, LLMResult) else res.get("usage", {})
    if not usage:
        return 0
    if "cache_read_input_tokens" in usage:  # Anthropic: input_tokens excludes cache reads/writes
        return int((usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
                   + (usage.get("cache_creation_input_tokens") or 0))
    return int(usage.get("input_tokens") or 0)


def make_client(spec: dict[str, Any], *, cache_dir: Path | str | None = None,
                client: Any = None, **kwargs: Any) -> AnthropicClient | OpenAIClient:
    """Build a client from a ``configs/models.yaml`` model entry."""
    params = dict(spec.get("params") or {})
    for forbidden in NEVER_SEND:
        if forbidden in params:
            raise ValueError(f"models.yaml params may not contain {forbidden!r}")
    if spec["provider"] == "anthropic":
        return AnthropicClient(spec["model"], cache_dir=cache_dir, client=client,
                               max_tokens=int(params.get("max_tokens", 16_000)),
                               effort=params.get("effort"), thinking=params.get("thinking"),
                               **kwargs)
    if spec["provider"] == "openai":
        return OpenAIClient(spec["model"], cache_dir=cache_dir, client=client,
                            max_output_tokens=int(params.get("max_output_tokens", 16_000)),
                            reasoning_effort=params.get("reasoning_effort"), **kwargs)
    raise ValueError(f"unknown provider {spec['provider']!r}")
