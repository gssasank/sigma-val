"""Disk cache, cache keys and JSON extraction (provider-independent)."""

from __future__ import annotations

import pytest

from sigma_val.llm_client import DiskCache, cache_key, extract_json

PARTS = ("1 Ontario v. Quon", "a" * 64, "original", "b" * 64, "claude-opus-5-5")


def test_cache_key_is_deterministic_and_sensitive_to_every_part():
    key = cache_key(*PARTS)
    assert key == cache_key(*PARTS) and len(key) == 64
    for i in range(len(PARTS)):
        changed = list(PARTS)
        changed[i] = changed[i] + "x"
        assert cache_key(*changed) != key
    assert cache_key(*PARTS, request_hash="c" * 64) != key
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
