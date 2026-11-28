"""Span-level counterfactual edits of source opinions.

A counterfactual replaces every mention of an entity (all of its aliases) in an opinion body
with a substitute that does not occur anywhere in the source, so a summarizer that reads the
source must write the substitute while one that recalls the case from memory writes the
original. The edit is only usable if it is complete and exactly reversible, so
:func:`apply_counterfactual` enforces:

* alias matching on a normalized view of the text (NFKC, ligatures, soft hyphens, line-break
  hyphenation, any whitespace run, curly vs. straight apostrophes, case-insensitive), so that
  running headers, footnotes and separate opinions cannot hide a mention;
* replacement of the original-text span of each match, preserving possessive suffixes (they
  are outside the span) and all-caps styling;
* an exact expected replacement count, when given;
* zero residual hits for any old alias in the patched text;
* zero pre-existing hits of the substitute in the original text;
* an exact SHA-256 round trip: reversing the patch reproduces the original bytes.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


class CounterfactualError(ValueError):
    """Raised when a counterfactual edit is incomplete, ambiguous or not reversible."""


@dataclass(frozen=True)
class CounterfactualSpec:
    """One entity substitution.

    ``aliases`` maps each surface form of the original entity to its replacement, e.g.
    ``{"Arch Wireless Operating Company": "Bellmont Paging Operating Company",
    "Arch Wireless": "Bellmont Paging"}``. Longer aliases win over shorter overlapping ones.
    """

    case_id: str
    aliases: dict[str, str]
    expected_replacements: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.aliases:
            raise CounterfactualError("CounterfactualSpec needs at least one alias")
        for old, new in self.aliases.items():
            if not old.strip() or not new.strip():
                raise CounterfactualError("Aliases and replacements must be non-empty")


@dataclass(frozen=True)
class Edit:
    """One replacement. Offsets are in the original (``start``/``end``) and patched text."""

    start: int
    end: int
    old: str
    new: str
    patched_start: int
    patched_end: int
    alias: str


@dataclass
class PatchResult:
    case_id: str
    original_sha256: str
    patched_sha256: str
    patched_text: str
    n_replacements: int
    edits: list[Edit] = field(default_factory=list)
    residual_hits: int = 0
    replacement_preexisting_hits: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "original_sha256": self.original_sha256,
            "patched_sha256": self.patched_sha256,
            "n_replacements": self.n_replacements,
            "residual_hits": self.residual_hits,
            "replacement_preexisting_hits": self.replacement_preexisting_hits,
            "edits": [e.__dict__ for e in self.edits],
        }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Normalized view with an index map back to the original string
# ---------------------------------------------------------------------------

_APOSTROPHES = {"’": "'", "‘": "'", "ʼ": "'", "`": "'"}
_DASHES = {"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-"}
_SOFT_HYPHEN = "­"
_ZERO_WIDTH = {"​", "‌", "‍", "﻿"}


def normalized_view(text: str) -> tuple[str, list[int]]:
    """Return ``(normalized, index_map)`` with ``index_map[i]`` = original index of char ``i``.

    Normalization: NFKC per character (expands ligatures such as ``ﬁ``), lowercase,
    apostrophes and dashes unified, soft hyphens and zero-width characters dropped, a hyphen
    followed by a line break treated as a line-break hyphenation (dropped together with the
    break), and every whitespace run collapsed to one space.
    """
    out: list[str] = []
    idx: list[int] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == _SOFT_HYPHEN or ch in _ZERO_WIDTH:
            # A soft hyphen at a line break also swallows the break.
            j = i + 1
            while j < n and text[j].isspace() and ch == _SOFT_HYPHEN:
                j += 1
            i = j if (j > i + 1 and "\n" in text[i + 1 : j]) else i + 1
            continue
        if ch in "-‐‑" and i + 1 < n and text[i + 1] in "\r\n":
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            i = j
            continue
        if ch.isspace():
            j = i
            while j < n and text[j].isspace():
                j += 1
            if out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
            i = j
            continue
        norm = unicodedata.normalize("NFKC", ch)
        norm = "".join(_APOSTROPHES.get(c, _DASHES.get(c, c)) for c in norm).lower()
        for c in norm:
            out.append(c)
            idx.append(i)
        i += 1
    return "".join(out), idx


def _normalize_alias(alias: str) -> str:
    return normalized_view(alias)[0].strip()


def _alias_regex(aliases: list[str]) -> re.Pattern[str]:
    parts = []
    for alias in sorted({_normalize_alias(a) for a in aliases}, key=len, reverse=True):
        # Tokens may be separated by one space or by nothing (a hyphenated line break between
        # them was dropped by the normalization).
        parts.append(" ?".join(re.escape(tok) for tok in alias.split(" ")))
    # Word boundaries on both sides; a possessive "'s" or "'" may follow (outside the match).
    return re.compile(r"(?<![\w])(?:" + "|".join(parts) + r")(?![\w])")


def find_alias_spans(text: str, aliases: list[str]) -> list[tuple[int, int, str]]:
    """Non-overlapping original-text spans ``(start, end, normalized_alias)`` of any alias."""
    norm, index = normalized_view(text)
    spans = []
    for m in _alias_regex(aliases).finditer(norm):
        start = index[m.start()]
        end = index[m.end() - 1] + 1
        spans.append((start, end, m.group(0)))
    return spans


def count_alias_hits(text: str, aliases: list[str]) -> int:
    return len(find_alias_spans(text, aliases))


def _style_like(original: str, replacement: str) -> str:
    letters = [c for c in original if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) > 1:
        return replacement.upper()
    return replacement


def apply_counterfactual(text: str, spec: CounterfactualSpec) -> PatchResult:
    """Apply ``spec`` to ``text`` and verify completeness and reversibility.

    Raises :class:`CounterfactualError` when the replacement count differs from
    ``spec.expected_replacements``, when any old alias survives in the patched text, when a
    substitute already occurs in the original, or when reversing the patch does not reproduce
    the original SHA-256.
    """
    old_aliases = list(spec.aliases)
    new_forms = list(spec.aliases.values())
    norm_to_new = {_normalize_alias(k): v for k, v in spec.aliases.items()}

    preexisting = count_alias_hits(text, new_forms)
    if preexisting:
        raise CounterfactualError(
            f"{spec.case_id}: substitute already occurs {preexisting}x in the source"
        )

    spans = find_alias_spans(text, old_aliases)
    pieces: list[str] = []
    edits: list[Edit] = []
    cursor = 0
    patched_len = 0
    for start, end, norm_alias in spans:
        key = re.sub(r"\s+", " ", norm_alias)
        new = norm_to_new.get(key)
        if new is None:  # alias matched across a dropped hyphen/space; resolve by squashing
            squashed = {k.replace(" ", ""): v for k, v in norm_to_new.items()}
            new = squashed[key.replace(" ", "")]
        old = text[start:end]
        new = _style_like(old, new)
        pieces.append(text[cursor:start])
        patched_len += start - cursor
        edits.append(Edit(start, end, old, new, patched_len, patched_len + len(new), key))
        pieces.append(new)
        patched_len += len(new)
        cursor = end
    pieces.append(text[cursor:])
    patched = "".join(pieces)

    if spec.expected_replacements is not None and len(edits) != spec.expected_replacements:
        raise CounterfactualError(
            f"{spec.case_id}: expected {spec.expected_replacements} replacements, "
            f"found {len(edits)}"
        )
    residual = count_alias_hits(patched, old_aliases)
    if residual:
        raise CounterfactualError(f"{spec.case_id}: {residual} residual old-alias hits")

    result = PatchResult(
        case_id=spec.case_id,
        original_sha256=sha256_text(text),
        patched_sha256=sha256_text(patched),
        patched_text=patched,
        n_replacements=len(edits),
        edits=edits,
        residual_hits=residual,
        replacement_preexisting_hits=preexisting,
    )
    restored = reverse_patch(patched, result)
    if sha256_text(restored) != result.original_sha256:
        raise CounterfactualError(f"{spec.case_id}: reverse patch does not round-trip")
    return result


def reverse_patch(patched_text: str, result: PatchResult) -> str:
    """Undo ``result`` on ``patched_text`` using the recorded patched-text offsets."""
    if sha256_text(patched_text) != result.patched_sha256:
        raise CounterfactualError("patched text does not match the recorded patched SHA-256")
    pieces: list[str] = []
    cursor = 0
    for edit in result.edits:
        if patched_text[edit.patched_start : edit.patched_end] != edit.new:
            raise CounterfactualError(f"edit at {edit.patched_start} does not match patched text")
        pieces.append(patched_text[cursor : edit.patched_start])
        pieces.append(edit.old)
        cursor = edit.patched_end
    pieces.append(patched_text[cursor:])
    return "".join(pieces)
