"""read_jsonl falls back to a gzipped sibling when the plain file is absent."""

import gzip
import json

from sigma_val.pipeline import read_jsonl, write_jsonl


def test_read_jsonl_prefers_plain_then_gz(tmp_path):
    rows = [{"a": 1}, {"b": "é"}]
    plain = tmp_path / "rows.jsonl"
    with gzip.open(tmp_path / "rows.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    assert read_jsonl(plain) == rows

    write_jsonl(plain, [{"plain": True}])
    assert read_jsonl(plain) == [{"plain": True}]


def test_read_jsonl_missing_returns_empty(tmp_path):
    assert read_jsonl(tmp_path / "absent.jsonl") == []
