"""Paragraph-aligned evidence windows and BM25 retrieval.

Claims are verified against short source windows rather than whole opinions: NLI and
MiniCheck models see at most 512 (DeBERTa) or 2048 (Flan-T5) tokens, so a claim is paired
with the top-k BM25 windows from the opinion body. Windows are built from whole paragraphs
(long paragraphs are split at sentence boundaries), never cross an opinion boundary (majority
vs. dissent), overlap by one paragraph, and keep the page, section type, speaker and character
offsets of the text they cover.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from sigma_val.text_utils import split_legal_sentences

TokenCounter = Callable[[str], int]

_WORD_RE = re.compile(r"\w+|[^\w\s]")


def approx_token_count(text: str) -> int:
    """Conservative subword-token estimate (words and punctuation x 1.3, rounded up).

    SentencePiece tokenizers (DeBERTa-v3, T5) produce roughly 1.1-1.3 tokens per word on legal
    prose; overestimating keeps windows inside the model limit when no tokenizer is loaded.
    """
    return math.ceil(len(_WORD_RE.findall(text)) * 1.3)


def hf_token_counter(tokenizer: Any) -> TokenCounter:
    """Exact token counter from a Hugging Face tokenizer (no special tokens)."""

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count


@dataclass(frozen=True)
class Window:
    """A contiguous span of source text used as an NLI premise."""

    window_id: int
    text: str
    char_start: int
    char_end: int
    page: int
    pages: tuple[int, ...]
    section_type: str
    speaker: str | None
    n_tokens: int

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["pages"] = list(self.pages)
        return out


@dataclass
class _Unit:
    text: str
    char_start: int
    char_end: int
    page: int
    section_type: str
    speaker: str | None
    n_tokens: int = 0
    group: tuple[str, str | None] = field(default=("", None))


def _split_long_paragraph(
    para: dict[str, Any], max_tokens: int, count: TokenCounter
) -> list[_Unit]:
    text: str = para["text"]
    base = int(para["char_start"])
    group = (para.get("section_type", "unknown"), para.get("speaker"))

    def unit(t: str, s: int, e: int) -> _Unit:
        return _Unit(t, s, e, int(para["page"]), group[0], group[1], count(t), group)

    if count(text) <= max_tokens:
        return [unit(text, base, base + len(text))]

    # Sentence spans located in the original paragraph so offsets stay exact.
    spans: list[tuple[int, int]] = []
    for s, e in _sentence_spans(text):
        if count(text[s:e]) <= max_tokens:
            spans.append((s, e))
        else:  # a single sentence over budget: hard-split on word boundaries
            spans.extend(_word_chunks(text, s, e, max_tokens, count))

    units: list[_Unit] = []
    cur: tuple[int, int] | None = None
    for s, e in spans:
        if cur is not None and count(text[cur[0] : e]) <= max_tokens:
            cur = (cur[0], e)
            continue
        if cur is not None:
            units.append(unit(text[cur[0] : cur[1]], base + cur[0], base + cur[1]))
        cur = (s, e)
    if cur is not None:
        units.append(unit(text[cur[0] : cur[1]], base + cur[0], base + cur[1]))
    return units


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of :func:`split_legal_sentences` output inside ``text``."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for sent in split_legal_sentences(text):
        # Sentences have collapsed whitespace; match them back with a whitespace-tolerant regex.
        pattern = r"\s+".join(re.escape(tok) for tok in sent.split())
        m = re.compile(pattern).search(text, pos)
        if m is None:
            continue
        spans.append((m.start(), m.end()))
        pos = m.end()
    if not spans:
        return [(0, len(text))]
    return spans


def _word_chunks(
    text: str, start: int, end: int, max_tokens: int, count: TokenCounter
) -> list[tuple[int, int]]:
    words = [(start + m.start(), start + m.end()) for m in re.finditer(r"\S+", text[start:end])]
    chunks: list[tuple[int, int]] = []
    first = 0
    for i in range(1, len(words) + 1):
        if i == len(words) or count(text[words[first][0] : words[i][1]]) > max_tokens:
            chunks.append((words[first][0], words[i - 1][1]))
            first = i
    return chunks


def build_windows(
    paragraphs: Sequence[dict[str, Any]],
    source_text: str | None = None,
    *,
    max_tokens: int = 300,
    count_tokens: TokenCounter = approx_token_count,
    overlap: bool = True,
) -> list[Window]:
    """Build overlapping, paragraph-aligned windows of about ``max_tokens`` tokens.

    ``paragraphs`` are dicts with ``text``, ``page``, ``char_start``, ``char_end`` and
    optionally ``section_type`` / ``speaker`` (the output of
    :func:`sigma_val.text_utils.split_syllabus_and_opinion`, filtered to one ``part``).
    Offsets refer to ``source_text`` when it is given; the window text is then sliced from it
    so ``source_text[w.char_start:w.char_end] == w.text`` holds exactly.

    Consecutive windows share one paragraph-sized unit (``overlap=True``). Windows never span
    two opinions (a change of ``section_type`` or ``speaker`` starts a new window).
    """
    units: list[_Unit] = []
    for para in paragraphs:
        units.extend(_split_long_paragraph(para, max_tokens, count_tokens))

    windows: list[Window] = []
    i = 0
    while i < len(units):
        group = units[i].group
        j = i
        while (
            j + 1 < len(units)
            and units[j + 1].group == group
            and count_tokens(_join(units[i : j + 2], source_text)) <= max_tokens
        ):
            j += 1
        chosen = units[i : j + 1]
        text = _join(chosen, source_text)
        pages = tuple(sorted({u.page for u in chosen}))
        windows.append(
            Window(
                window_id=len(windows),
                text=text,
                char_start=chosen[0].char_start,
                char_end=chosen[-1].char_end,
                page=chosen[0].page,
                pages=pages,
                section_type=group[0],
                speaker=group[1],
                n_tokens=count_tokens(text),
            )
        )
        if j + 1 >= len(units):
            break
        # Overlap by one unit when the window holds more than one and the next unit is in the
        # same opinion; otherwise advance past the window.
        if overlap and j > i and units[j + 1].group == group:
            i = j
        else:
            i = j + 1
    return windows


def _join(units: Sequence[_Unit], source_text: str | None) -> str:
    if source_text is not None:
        return source_text[units[0].char_start : units[-1].char_end]
    return "\n\n".join(u.text for u in units)


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were"
    " which with".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")


def bm25_tokenize(text: str) -> list[str]:
    """Lowercase word tokens without a small stopword list; digits are kept (citations)."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class RetrievalHit:
    window: Window
    score: float
    rank: int


class BM25Retriever:
    """BM25Okapi over windows with deterministic tie-breaking (lower window id wins)."""

    def __init__(self, windows: Sequence[Window], *, k1: float = 1.5, b: float = 0.75) -> None:
        from rank_bm25 import BM25Okapi

        if not windows:
            raise ValueError("BM25Retriever needs at least one window")
        self.windows = list(windows)
        self._bm25 = BM25Okapi([bm25_tokenize(w.text) or ["_"] for w in self.windows], k1=k1, b=b)

    def top_k(self, query: str, k: int = 5) -> list[RetrievalHit]:
        scores = self._bm25.get_scores(bm25_tokenize(query))
        order = sorted(range(len(self.windows)), key=lambda i: (-float(scores[i]), i))[:k]
        return [
            RetrievalHit(self.windows[i], float(scores[i]), rank)
            for rank, i in enumerate(order, start=1)
        ]


def fits_in_model(
    premise: str,
    hypothesis: str,
    *,
    count_tokens: TokenCounter = approx_token_count,
    max_length: int = 512,
    n_special_tokens: int = 3,
) -> bool:
    """True when ``[CLS] premise [SEP] hypothesis [SEP]`` fits in ``max_length`` tokens."""
    return count_tokens(premise) + count_tokens(hypothesis) + n_special_tokens <= max_length


def max_window_tokens_for_claim(
    claim: str,
    *,
    count_tokens: TokenCounter = approx_token_count,
    max_length: int = 512,
    n_special_tokens: int = 3,
) -> int:
    """Largest premise budget that still leaves room for ``claim`` in ``max_length``."""
    return max_length - n_special_tokens - count_tokens(claim)
