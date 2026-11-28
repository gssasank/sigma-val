"""Text utilities for U.S. Supreme Court opinions.

Three jobs live here:

* :func:`split_legal_sentences` splits legal prose into sentences without breaking on
  reporter citations (``U.S.C.``, ``S. Ct.``, ``F. 3d``), case-name ``v.``, ``Id.``,
  ``No.``, corporate abbreviations or personal initials.
* :func:`extract_pdf_pages` reads a slip opinion, preliminary print or scanned
  U.S. Reports PDF page by page with PyMuPDF, strips the running header (page number,
  caption, ``Cite as`` line, section label) and print-shop footers, and rebuilds
  paragraphs from line geometry.
* :func:`split_syllabus_and_opinion` cuts the reporter's syllabus from the opinion body
  at the first ``... delivered the opinion of the Court`` / ``PER CURIAM`` marker and tags
  every opinion paragraph as ``majority``, ``concurrence``, ``dissent``, ``per_curiam`` or
  ``unknown`` together with the authoring Justice.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

_PROTECT = "\x00"  # stands in for a protected period while splitting

# Abbreviations that never end a sentence in legal prose (case-sensitive, matched as whole
# tokens). Multi-token reporter abbreviations ("S. Ct.", "L. Ed.", "F. 3d") are covered by
# their parts: single capital initials plus "Ct", "Ed", "Supp" below.
_ABBREVIATIONS: tuple[str, ...] = (
    # citation and court vocabulary
    "v", "vs", "Id", "id", "Ibid", "ibid", "No", "Nos", "Ct", "Ed", "Supp", "App", "Cir",
    "Pet", "Resp", "Br", "Rep", "Reg", "Stat", "Ann", "Rev", "Cong", "Sess", "Doc", "Const",
    "Amdt", "Art", "art", "Sec", "sec", "Ch", "ch", "cl", "Cl", "pt", "Pt", "n", "nn", "p",
    "pp", "Pp", "P", "ff", "cf", "Cf", "seq", "al", "Dist", "Div", "Dept", "Dept's", "Assn",
    "Assns", "Comm", "Comm'n", "Commn", "Bd", "Educ", "Admin", "Auth", "Govt", "Gov't",
    "Nat", "Natl", "Int", "Intl", "Inc", "Co", "Corp", "Ltd", "Bros", "Mfg", "Ins", "Mut",
    "Univ", "Hosp", "Ry", "R", "Ass'n", "Jr", "Sr", "Esq", "J", "JJ", "C", "Mr", "Mrs",
    "Ms", "Dr", "Prof", "Gen", "Atty", "Sen", "Rep", "Gov", "Hon", "St", "Ave", "Mt", "Ft",
    # months
    "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sept", "Sep", "Oct", "Nov", "Dec",
    # state abbreviations common in reporter citations
    "Ala", "Ariz", "Ark", "Cal", "Colo", "Conn", "Del", "Fla", "Ga", "Ill", "Ind", "Kan",
    "Ky", "La", "Md", "Mass", "Mich", "Minn", "Miss", "Mo", "Mont", "Neb", "Nev", "Okla",
    "Ore", "Pa", "Tenn", "Tex", "Va", "Vt", "Wash", "Wis", "Wyo",
    # Latin and editorial
    "e.g", "i.e", "etc", "viz", "approx", "op", "ed", "eds", "ex", "rel",
)
_ABBREV_RE = re.compile(
    r"(?<![\w.’'])(?:" + "|".join(re.escape(a) for a in sorted(set(_ABBREVIATIONS), key=len,
                                                               reverse=True)) + r")\."
)
# Dotted acronyms: U.S., U.S.C., D.C., N.Y., e.g., i.e. (two or more single letters).
_DOTTED_ACRONYM_RE = re.compile(r"(?<![\w.])(?:[A-Za-z]\.){2,}")
# Single capital initials: "Anthony M. Kennedy", "F. 3d", "S. Ct.", "L. Ed."
_INITIAL_RE = re.compile(r"(?<![\w.’'])[A-Z]\.")
# Spaced reporter forms: "U. S.", "U. S. C.", "D. C." (initials already cover each part).
_SECTION_NUMBER_RE = re.compile(r"(?<=\d)\.(?=\d)")
# A sentence boundary: terminal punctuation, optional closing quotes/brackets, whitespace,
# then an optional opening quote/bracket and an uppercase letter.
_BOUNDARY_RE = re.compile(r"[.!?][\"'”’)\]]*(\s+)(?=[\"“‘'(\[]*[A-Z])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n+")


def _protect(text: str) -> str:
    def dots_to_placeholder(match: re.Match[str]) -> str:
        return match.group(0).replace(".", _PROTECT)

    text = _SECTION_NUMBER_RE.sub(_PROTECT, text)
    text = _DOTTED_ACRONYM_RE.sub(dots_to_placeholder, text)
    text = _ABBREV_RE.sub(dots_to_placeholder, text)
    text = _INITIAL_RE.sub(dots_to_placeholder, text)
    return text


def split_legal_sentences(text: str) -> list[str]:
    """Split legal prose into sentences.

    Paragraph breaks (blank lines) always end a sentence. Inside a paragraph, whitespace is
    collapsed and a boundary is placed after ``.``, ``!`` or ``?`` (plus any closing quotes)
    when the next token starts with an uppercase letter, except after protected tokens:
    reporter and statute abbreviations (``U.S.C.``, ``U. S.``, ``S. Ct.``, ``F. 2d``,
    ``L. Ed.``), ``v.``, ``Id.``, ``No.``, corporate suffixes (``Inc.``, ``Co.``,
    ``Corp.``), court words (``Dist.``, ``Cir.``, ``App.``, ``Supp.``, ``Ct.``), ``J.`` /
    ``JJ.``, ``Art.`` / ``Sec.``, personal initials and decimal or section numbers.

    The trade-off is deliberate: a sentence that genuinely ends in a protected token
    (``... the U.S. The Court``) is kept joined to the next one rather than risking a split
    inside a citation.
    """
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_RE.split(text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        protected = _protect(paragraph)
        start = 0
        for match in _BOUNDARY_RE.finditer(protected):
            sentence = protected[start : match.start(1)].strip()
            if sentence:
                sentences.append(sentence.replace(_PROTECT, "."))
            start = match.end(1)
        tail = protected[start:].strip()
        if tail:
            sentences.append(tail.replace(_PROTECT, "."))
    return sentences


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
                            "ﬆ": "st"})
_SOFT_HYPHEN = "­"

_JUSTICE_NAME = r"[A-Z][A-Za-z’'\-]+"
_LABEL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^syllabus\.?$",
        r"^opinion of the court\.?$",
        r"^per curiam\.?$",
        r"^counsel(?: for parties)?\.?$",
        r"^(?:appendix to )?opinion of " + _JUSTICE_NAME + r",\s*(?:C\.\s*)?J\.?$",
        r"^(?:appendix to )?opinion of the court\.?$",
        r"^(?:appendix to )?opinion of " + _JUSTICE_NAME + r",\s*(?:C\.\s*)?J\.?,?.*$",
        r"^(?:statement|opinion) of " + _JUSTICE_NAME + r",\s*(?:C\.\s*)?J\.?.*$",
        r"^" + _JUSTICE_NAME + r",\s*(?:C\.\s*)?J\.,\s*(?:concurring|dissenting|respecting)"
        r"[\w\s,.’'\-–—]*$",
    )
)
_MISC_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^[,.]?\s*\d{1,4}\s*$",  # printed page number
        r"^\(slip opinion\)$",
        r"^october term,?\s*\d{4}\.?$",
        r"^cite as:.*$",
        r"^\d{1,4}\s+u\.\s*s\.\s*(?:\d{1,4}|_+)?\.?$",  # "347 U. S."
    )
)
_FOOTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^[\d\s\-–—.]{1,30}$"),  # page numbers and GPO jacket codes "288037 0-54--36"
)
_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "NOTE: Where it is feasible, a syllabus",
    "NOTICE: This opinion is subject to formal revision",
)


@dataclass
class _Line:
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    text: str

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 1.0)


def _clean_line_text(text: str) -> str:
    text = text.translate(_LIGATURES).replace(" ", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def _visual_lines(page: Any) -> list[_Line]:
    """Return non-empty visual lines of a PyMuPDF page, merging same-baseline fragments."""
    raw: list[_Line] = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            chars = [(c, s["size"]) for s in line["spans"] for c in s.get("chars", [])]
            visible = [(c, size) for c, size in chars if not c["c"].isspace()]
            if not visible:
                continue
            text = "".join(c["c"] for c, _ in chars)
            # Max size of a visible glyph: names set in small caps and superscript footnote
            # markers are smaller than the line's body size, never larger.
            size = max(size for _, size in visible)
            # Geometry from visible glyphs only: leading spaces would hide an indent.
            _, y0, _, y1 = line["bbox"]
            x0 = min(c["bbox"][0] for c, _ in visible)
            x1 = max(c["bbox"][2] for c, _ in visible)
            raw.append(_Line(x0, y0, x1, y1, float(size), text))
    raw.sort(key=lambda ln: ((ln.y0 + ln.y1) / 2, ln.x0))

    merged: list[_Line] = []
    for line in raw:
        if merged:
            prev = merged[-1]
            same_row = abs((prev.y0 + prev.y1) / 2 - (line.y0 + line.y1) / 2) < 0.45 * min(
                prev.height, line.height
            )
            if same_row:
                left, right = (prev, line) if prev.x0 <= line.x0 else (line, prev)
                merged[-1] = _Line(
                    left.x0,
                    min(prev.y0, line.y0),
                    max(prev.x1, line.x1),
                    max(prev.y1, line.y1),
                    max(left.size, right.size),
                    left.text.rstrip() + " " + right.text.lstrip(),
                )
                continue
        merged.append(line)
    for line in merged:
        line.text = _clean_line_text(line.text)
    return [ln for ln in merged if ln.text]


def _is_label(text: str) -> bool:
    text = text.strip()
    return len(text) <= 90 and any(p.match(text) for p in _LABEL_PATTERNS)


def _scan_row_is_header_band(line: _Line, page_height: float) -> bool:
    return line.y0 <= 0.25 * page_height and len(line.text) <= 160


def _strip_label_prefix(text: str) -> str:
    """Drop a leading page number / volume cite that OCR merged onto a label line."""
    return re.sub(r"^(?:\d{1,4}\s+(?:U\.\s*S\.\s*)?)", "", text.strip()).strip()


def _label_candidates(text: str) -> list[str]:
    """Candidate label strings in one header row.

    Rows can carry a page number or "347 U. S." on the same baseline, the same label twice
    (overlaid text in some slip opinions), or two stacked labels ("Opinion of the Court" and
    "Opinion of ALITO, J." for a plurality part).
    """
    text = text.strip()
    cands = [text, _strip_label_prefix(text), re.sub(r"\s+\d{1,4}\s+U\.\s*S\.\s*$", "", text)]
    if m := re.match(r"^(.+?)(?:\s+\1)+$", text):
        cands.append(m.group(1))
    pieces = re.split(r"\s+(?=(?:Opinion of|Appendix to|Statement of)\b)", text,
                      flags=re.IGNORECASE)
    cands += [_strip_label_prefix(piece) for piece in pieces]
    return [c for c in cands if c]


def _split_header(lines: list[_Line], page_height: float) -> tuple[list[_Line], list[_Line]]:
    """Split visual lines into (header lines, remaining lines)."""
    label_idx: int | None = None
    for i, line in enumerate(lines):
        if not _scan_row_is_header_band(line, page_height):
            break
        if len(line.text) > 75 and not re.match(r"^(.+?)(?:\s+\1)+$", line.text):
            break
        if any(_is_label(c) for c in _label_candidates(line.text)):
            label_idx = i
            # Labels can repeat or stack on the same band ("Appendix to opinion of ...").
            while label_idx + 1 < len(lines) and lines[label_idx + 1].y0 <= line.y1 + 3:
                label_idx += 1
            break
    if label_idx is not None:
        return lines[: label_idx + 1], lines[label_idx + 1 :]

    count = 0
    for line in lines:
        if line.y1 > 0.2 * page_height:
            break
        parts = re.split(r"\s+(?=\()|\s{2,}", line.text)
        is_caption = " v. " in line.text and _upper_ratio(line.text) > 0.7
        whole = any(p.match(line.text) for p in _MISC_HEADER_PATTERNS)
        if is_caption or whole or all(any(p.match(x.strip()) for p in _MISC_HEADER_PATTERNS)
                                      for x in parts if x.strip()):
            count += 1
        else:
            break
    return lines[:count], lines[count:]


def _upper_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def _split_footer(lines: list[_Line], page_height: float) -> tuple[list[_Line], list[_Line]]:
    footer: list[_Line] = []
    body = list(lines)
    while body and body[-1].y0 > 0.9 * page_height and any(
        p.match(body[-1].text) for p in _FOOTER_PATTERNS
    ):
        footer.insert(0, body.pop())
    return body, footer


def _header_label(header: list[_Line]) -> str | None:
    labels: list[str] = []
    for line in header:
        pieces = re.split(r"\s+(?=(?:Opinion of|Appendix to|Statement of)\b)", line.text,
                          flags=re.IGNORECASE)
        for piece in pieces:
            for cand in _label_candidates(piece):
                if _is_label(cand):
                    if cand not in labels:
                        labels.append(cand)
                    break
    if not labels:
        return None
    return " | ".join(labels)


def _printed_page(header: list[_Line]) -> str | None:
    for line in header:
        text = re.sub(r"Cite as:.*?\(\d{4}\)", " ", line.text, flags=re.IGNORECASE)
        text = re.sub(r"OCTOBER TERM,?\s*\d{4}", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"\d{1,4}\s+U\.\s*S\.", " ", text)
        for tok in re.split(r"\s+", text):
            tok = tok.strip(",.")
            if tok.isdigit() and len(tok) <= 4:
                return tok
    return None


def _word_vocabulary(lines_per_page: list[list[_Line]]) -> set[str]:
    vocab: set[str] = set()
    for lines in lines_per_page:
        for line in lines:
            words = line.text.replace(_SOFT_HYPHEN, "").split()
            # The last token may be a line-break fragment; it does not enter the vocabulary.
            for w in words[:-1]:
                vocab.add(w.strip("“”\"'’‘()[],.;:!?").lower())
    return vocab


def _join_lines(lines: list[_Line], vocab: set[str]) -> str:
    out = ""
    for line in lines:
        text = line.text
        if not out:
            out = text
            continue
        if out.endswith(_SOFT_HYPHEN):
            out = out[:-1] + text
        elif re.search(r"[A-Za-z]-$", out) and re.match(r"[a-z]", text):
            left = re.split(r"\s", out)[-1].strip("“”\"'’‘([")
            right = re.split(r"\s", text)[0].strip("“”\"'’‘()[],.;:!?")
            joined = (left[:-1] + right).lower()
            hyphenated = (left + right).lower()
            if joined in vocab or hyphenated not in vocab:
                out = out[:-1] + text  # line-break hyphenation
            else:
                out = out + text  # genuine compound such as "work-related"
        else:
            out = out + " " + text
    return out.replace(_SOFT_HYPHEN, "").strip()


def _paragraphs(lines: list[_Line], vocab: set[str]) -> list[dict[str, Any]]:
    if not lines:
        return []
    long_lines = [ln.x0 for ln in lines if len(ln.text) > 30] or [ln.x0 for ln in lines]
    left_margin = sorted(long_lines)[len(long_lines) // 10]
    size_counter: Counter[float] = Counter()
    for ln in lines:
        size_counter[round(ln.size)] += len(ln.text)
    # Body size: the largest font holding at least 20% of the page's characters (a page
    # dominated by a long footnote or amici listing still has opinion text as its body).
    total_chars = sum(size_counter.values())
    body_size = max(sz for sz, n in size_counter.items() if n >= 0.2 * total_chars)

    right_edges = [ln.x1 for ln in lines if len(ln.text) > 30] or [ln.x1 for ln in lines]
    right_margin = sorted(right_edges)[(9 * len(right_edges)) // 10]

    groups: list[list[_Line]] = []
    first_x0 = body_x0 = 0.0
    for line in lines:
        start_new = not groups
        if groups:
            prev = groups[-1][-1]
            gap = line.y0 - prev.y1
            # A short line ending a sentence, followed by an indented line, closes a paragraph
            # ("JUSTICE THOMAS delivered the opinion of the Court." + first body line).
            closes = prev.text.rstrip()[-1:] in ".:;!?”\"')]" and (
                prev.x1 < right_margin - 15 or len(groups[-1]) == 1
            )
            if gap > max(3.0, 0.6 * prev.height) or abs(line.size - prev.size) > 1.5:
                start_new = True
            elif (
                closes
                and line.x0 > left_margin + 4
                # not inside an indented block (block quote, NOTE boilerplate), where every
                # line is indented and short sentence-final lines are ordinary
                and not (len(groups[-1]) > 1 and body_x0 > left_margin + 4)
            ):
                start_new = True
            elif len(groups[-1]) == 1:
                # Second line: an indented first line may be followed by a line at the margin,
                # but a centered heading ("I", "III-A") followed by body text is two paragraphs.
                start_new = line.x0 > first_x0 + 6 or line.x0 < first_x0 - 16
            else:
                start_new = abs(line.x0 - body_x0) > 6
        if start_new:
            groups.append([line])
            first_x0 = line.x0
            body_x0 = line.x0
        else:
            if len(groups[-1]) == 1:
                body_x0 = line.x0
            groups[-1].append(line)

    paragraphs: list[dict[str, Any]] = []
    for group in groups:
        text = _join_lines(group, vocab)
        if not text:
            continue
        size = statistics.median(ln.size for ln in group)
        paragraphs.append(
            {
                "text": text,
                "font_size": round(float(size), 2),
                "is_footnote": size < body_size - 1.5,
                "indent": round(group[0].x0 - left_margin, 1),
                "bbox": [
                    round(min(ln.x0 for ln in group), 1),
                    round(group[0].y0, 1),
                    round(max(ln.x1 for ln in group), 1),
                    round(group[-1].y1, 1),
                ],
            }
        )
    return paragraphs


def extract_pdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract a Supreme Court PDF page by page.

    Returns one dict per physical page with keys ``page`` (1-based physical page),
    ``printed_page`` (page number printed in the running header, if any), ``label``
    (running-header section label such as ``"Syllabus"``, ``"Opinion of the Court"`` or
    ``"ALITO, J., dissenting"``), ``header`` and ``footer`` (stripped lines), ``paragraphs``
    (rebuilt paragraphs with font size, footnote flag and bounding box) and ``text``
    (paragraphs joined by blank lines). Ligatures are expanded, soft hyphens removed, and
    line-break hyphenation undone using the document's own vocabulary.
    """
    import pymupdf

    pdf_path = Path(pdf_path)
    with pymupdf.open(pdf_path) as doc:
        layouts = []
        for page in doc:
            lines = _visual_lines(page)
            header, rest = _split_header(lines, page.rect.height)
            body, footer = _split_footer(rest, page.rect.height)
            layouts.append((header, body, footer))

    vocab = _word_vocabulary([body for _, body, _ in layouts])
    pages: list[dict[str, Any]] = []
    for idx, (header, body, footer) in enumerate(layouts, start=1):
        paragraphs = _paragraphs(body, vocab)
        pages.append(
            {
                "page": idx,
                "printed_page": _printed_page(header),
                "label": _header_label(header),
                "header": [ln.text for ln in header],
                "footer": [ln.text for ln in footer],
                "paragraphs": paragraphs,
                "text": "\n\n".join(p["text"] for p in paragraphs),
            }
        )
    return pages


# ---------------------------------------------------------------------------
# Syllabus / opinion splitting and opinion tagging
# ---------------------------------------------------------------------------

SECTION_TYPES = ("syllabus", "majority", "concurrence", "dissent", "per_curiam", "unknown")

_JUSTICE_PREFIX = r"(?:MR\.\s+|MADAM\s+|THE\s+)?(?:CHIEF\s+)?JUSTICE"
_MAJORITY_RE = re.compile(
    r"^" + _JUSTICE_PREFIX + r"(?:\s+(?P<name>" + _JUSTICE_NAME + r"))?\s+"
    r"(?:delivered the opinion of the Court|announced the judgment of the Court)",
    re.IGNORECASE,
)
_PER_CURIAM_RE = re.compile(r"^PER\s+CURIAM\.?(?:\s|$)", re.IGNORECASE)
_SEPARATE_RE = re.compile(
    r"^" + _JUSTICE_PREFIX + r"(?:\s+(?P<name>" + _JUSTICE_NAME + r"))?"
    r"(?:\s*,\s*with whom[^.]{0,500}?(?:join|joins|joined)(?:[^,.]{0,80})?)?"
    r"\s*,\s*(?P<kind>concurring|dissenting)"
    r"(?P<rest>(?:,?\s+(?:in|and|from|the|part|parts?|judgment|concurring|dissenting|denial|of"
    r"|certiorari|with|respect|to|opinion|[IVX]+(?:[-–][A-Z0-9]+)*))*)\s*\.",
    re.IGNORECASE,
)
_LINEUP_RE = re.compile(
    r"^" + _JUSTICE_NAME + r",\s*(?:C\.\s*)?J\.,\s*(?:delivered|announced|filed)", re.IGNORECASE
)
_LINEUP_CONT_RE = re.compile(
    r"^(?:[a-z]|joined\b|" + _JUSTICE_NAME + r",\s*(?:C\.\s*)?J\.,\s*(?:filed|joined|took)|"
    + _JUSTICE_NAME + r"(?:,\s*" + _JUSTICE_NAME + r")*,?\s+and\s+" + _JUSTICE_NAME
    + r",\s*JJ\.)"
)
_COUNSEL_RE = re.compile(
    r"\b(?:argued|reargued) (?:and reargued )?the causes? for\b|\bargued the cause\b"
)
_STATEMENT_RE = re.compile(
    r"^Statement of\s+" + _JUSTICE_PREFIX + r"\s+(?P<name>" + _JUSTICE_NAME + r")",
    re.IGNORECASE,
)
_HEADER_SEPARATE_RE = re.compile(
    r"^(?P<name>" + _JUSTICE_NAME + r"),\s*(?:C\.\s*)?J\.,\s*(?P<rest>.*)$", re.IGNORECASE
)
_HEADER_OPINION_OF_RE = re.compile(
    r"^(?:appendix to )?(?:opinion|statement) of (?P<name>" + _JUSTICE_NAME + r"),",
    re.IGNORECASE,
)
_TITLE_BLOCK_RE = re.compile(
    r"^(?:SUPREME COURT OF THE UNITED STATES|No(?:s)?\.\s|_{3,}|\[[A-Z][a-z]+ \d{1,2}, \d{4}\]"
    r"|ON (?:WRIT|PETITION|APPEAL|APPLICATION)|CERTIORARI TO|APPEAL FROM)",
    re.IGNORECASE,
)


def _classify_separate(kind: str, rest: str) -> str:
    text = f"{kind} {rest}".lower()
    return "dissent" if "dissent" in text else "concurrence"


def _norm_name(name: str | None) -> str | None:
    return name.upper().replace("’", "'") if name else None


def _parse_marker(text: str) -> tuple[str, str | None, str] | None:
    """Detect an opinion-start paragraph. Returns (section_type, speaker, marker)."""
    head = text[:900]
    if m := _MAJORITY_RE.match(head):
        speaker = _norm_name(m.group("name"))
        if speaker is None and "CHIEF" in head[: m.end()].upper():
            speaker = "CHIEF JUSTICE"
        return "majority", speaker, head[: m.end()]
    if m := _PER_CURIAM_RE.match(head):
        return "per_curiam", None, head[: m.end()].strip()
    if m := _SEPARATE_RE.match(head):
        speaker = _norm_name(m.group("name"))
        if speaker is None:
            speaker = "CHIEF JUSTICE"
        return _classify_separate(m.group("kind"), m.group("rest")), speaker, head[: m.end()]
    if m := _STATEMENT_RE.match(head):
        return "unknown", _norm_name(m.group("name")), head[: m.end()]
    return None


def _parse_header_label(label: str | None) -> tuple[str | None, str | None]:
    """Map a running-header label to (section_type or None, speaker or None)."""
    if not label:
        return None, None
    first = label.split(" | ")[0].strip().rstrip(".")
    low = first.lower()
    if low == "syllabus":
        return "syllabus", None
    if low in {"counsel", "counsel for parties"}:
        return "front_matter", None
    if low in {"opinion of the court", "appendix to opinion of the court"}:
        return "majority", None
    if low == "per curiam":
        return "per_curiam", None
    if m := _HEADER_SEPARATE_RE.match(first):
        rest = m.group("rest")
        if re.search(r"concurring|dissenting", rest, re.IGNORECASE):
            kind = "dissenting" if re.search("dissent", rest, re.IGNORECASE) else "concurring"
            return _classify_separate(kind, rest), _norm_name(m.group("name"))
        return "unknown", _norm_name(m.group("name"))
    if m := _HEADER_OPINION_OF_RE.match(first):
        return None, _norm_name(m.group("name"))
    return None, None


def _is_boilerplate(text: str) -> bool:
    return text.startswith(_BOILERPLATE_PREFIXES)


def _is_title_block(text: str) -> bool:
    return bool(_TITLE_BLOCK_RE.match(text)) or (
        len(text) < 160 and _upper_ratio(text) > 0.8 and " v. " in text
    ) or (len(text) < 160 and text.upper().startswith(("ON WRIT", "ON PETITION")))


_TERMINAL_RE = re.compile(r"[.!?:;”\"')\]]\s*(?:\d{1,3})?$")


def _merge_page_continuations(flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rejoin body paragraphs that a page break split in two.

    The last body (non-footnote) paragraph of a page is merged with the first body paragraph
    of the next page when it does not end a sentence and the continuation starts in lowercase.
    A trailing line-break hyphen is removed. Footnotes keep their place after the merged
    paragraph.
    """
    out: list[dict[str, Any]] = []
    last_body: dict[int, int] = {}  # page -> index in out of its last body paragraph
    for para in flat:
        prev_page = para["page"] - 1
        if (
            not para["is_footnote"]
            and para["page"] not in last_body  # first body paragraph on its page
            and prev_page in last_body
            and re.match(r"[a-z]", para["text"])
        ):
            target = out[last_body[prev_page]]
            if not _TERMINAL_RE.search(target["text"]):
                if re.search(r"[A-Za-z]-$", target["text"]):
                    target["text"] = target["text"][:-1] + para["text"]
                else:
                    target["text"] = target["text"] + " " + para["text"]
                target["end_page"] = para["page"]
                last_body[para["page"]] = last_body[prev_page]
                continue
        out.append(dict(para))
        if not para["is_footnote"]:
            last_body[para["page"]] = len(out) - 1
    return out


def split_syllabus_and_opinion(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate the reporter's syllabus from the opinion body and tag opinion sections.

    The boundary is the first paragraph that opens an opinion of the Court
    (``JUSTICE KENNEDY delivered the opinion of the Court.``, ``CHIEF JUSTICE ROBERTS
    delivered ...``, ``MR. CHIEF JUSTICE WARREN delivered ...``, ``... announced the
    judgment of the Court ...`` or ``PER CURIAM.``). The syllabus's own line-up sentence
    (``KENNEDY, J., delivered the opinion of the Court ...``) does not match because it lacks
    the ``JUSTICE`` prefix. If no marker is found, the first page whose running header is an
    opinion label is used instead (``method == "header_fallback"``).

    Material between the syllabus and the boundary that is not under a ``Syllabus`` running
    header (counsel listings, slip-opinion title blocks) is returned as ``front_matter``.
    Slip-opinion ``NOTE:``/``NOTICE:`` boilerplate is dropped.

    Every paragraph is returned with ``page``, ``part`` (``syllabus``, ``front_matter`` or
    ``opinion``), ``section_type``, ``speaker``, ``is_footnote`` and ``char_start`` /
    ``char_end`` offsets into the ``syllabus``, ``front_matter`` or ``opinion_body`` string it
    belongs to (paragraphs are joined with a blank line). ``opinions`` lists contiguous
    opinion runs (type, speaker, first and last page).
    """
    flat: list[dict[str, Any]] = []
    for page in pages:
        for p_idx, para in enumerate(page["paragraphs"]):
            if _is_boilerplate(para["text"]):
                continue
            flat.append(
                {
                    "page": page["page"],
                    "page_label": page.get("label"),
                    "page_paragraph": p_idx,
                    "text": para["text"],
                    "is_footnote": bool(para.get("is_footnote", False)),
                }
            )
    if not flat:
        raise ValueError("No paragraphs to split")
    flat = _merge_page_continuations(flat)

    boundary_idx: int | None = None
    method = "text_marker"
    marker_text = ""
    for i, para in enumerate(flat):
        parsed = _parse_marker(para["text"])
        htype, _ = _parse_header_label(para["page_label"])
        # A plurality syllabus can quote "JUSTICE ALITO delivered the opinion of the Court with
        # respect to Parts ..."; the real opinion never starts under a "Syllabus" header.
        if (
            parsed
            and parsed[0] in {"majority", "per_curiam"}
            and not para["is_footnote"]
            and htype != "syllabus"
        ):
            boundary_idx, marker_text = i, parsed[2]
            break
    if boundary_idx is None:
        method = "header_fallback"
        for i, para in enumerate(flat):
            htype, _ = _parse_header_label(para["page_label"])
            if htype not in {None, "syllabus", "front_matter"}:
                boundary_idx, marker_text = i, para["page_label"] or ""
                break
    if boundary_idx is None:
        raise ValueError("Could not locate the start of the opinion of the Court")

    # Pre-boundary: syllabus vs front matter. The syllabus ends with the line-up paragraph
    # ("KENNEDY, J., delivered the opinion of the Court, in which ..."); anything after it
    # (counsel listings, title blocks) is front matter.
    lineup_idx = max(
        (i for i in range(boundary_idx) if _LINEUP_RE.match(flat[i]["text"])), default=None
    )
    if lineup_idx is not None:
        # The line-up sentence may wrap into following paragraphs ("and GINSBURG, ... joined.").
        while lineup_idx + 1 < boundary_idx and _LINEUP_CONT_RE.match(
            flat[lineup_idx + 1]["text"]
        ):
            lineup_idx += 1
    counsel_idx = next(
        (i for i in range(boundary_idx) if _COUNSEL_RE.search(flat[i]["text"])), None
    )
    cut = min(
        x for x in (lineup_idx + 1 if lineup_idx is not None else None, counsel_idx,
                    boundary_idx) if x is not None
    )
    for i, para in enumerate(flat[:boundary_idx]):
        htype, _ = _parse_header_label(para["page_label"])
        is_title = _is_title_block(para["text"])
        syllabus_page = htype in {"syllabus", "front_matter"} or htype is None
        if i < cut and syllabus_page and not (is_title and htype != "syllabus"):
            para.update(part="syllabus", section_type="syllabus", speaker="REPORTER")
        else:
            para.update(part="front_matter", section_type="unknown", speaker=None)
    # Slip opinions put the majority's title block under an "Opinion of the Court" header
    # right before the marker; it is already front matter by the rule above.

    # Post-boundary: opinion state machine.
    opinion = flat[boundary_idx:]
    first = _parse_marker(opinion[0]["text"])
    state_type, state_speaker = (first[0], first[1]) if first else _parse_header_label(
        opinion[0]["page_label"]
    )
    state_type = state_type or "unknown"
    by_page: dict[int, list[int]] = {}
    for j, para in enumerate(opinion):
        by_page.setdefault(para["page"], []).append(j)

    markers: dict[int, tuple[str, str | None, str]] = {}
    for j, para in enumerate(opinion):
        if para["is_footnote"]:
            continue
        parsed = _parse_marker(para["text"])
        if parsed:
            markers[j] = parsed

    for page_no in sorted(by_page):
        idxs = by_page[page_no]
        htype, hspeaker = _parse_header_label(opinion[idxs[0]]["page_label"])
        page_markers = [j for j in idxs if j in markers]
        header_disagrees = (hspeaker is not None and hspeaker != state_speaker) or (
            htype not in {None, "syllabus", "front_matter"} and htype != state_type
        )
        if page_markers:
            first_marker = page_markers[0]
            before = [j for j in idxs if j < first_marker]
            if before and all(_is_title_block(opinion[j]["text"]) for j in before):
                m_type, m_speaker, _ = markers[first_marker]
                state_type, state_speaker = m_type, m_speaker
        elif header_disagrees:
            state_type = htype if htype not in {None, "syllabus", "front_matter"} else (
                state_type if hspeaker == state_speaker else "unknown"
            )
            state_speaker = hspeaker if hspeaker is not None else state_speaker
        for j in idxs:
            if j in markers:
                state_type, state_speaker, _ = markers[j]
            opinion[j].update(part="opinion", section_type=state_type, speaker=state_speaker)

    # Assemble strings and offsets.
    texts: dict[str, list[str]] = {"syllabus": [], "front_matter": [], "opinion": []}
    offsets = {"syllabus": 0, "front_matter": 0, "opinion": 0}
    paragraphs: list[dict[str, Any]] = []
    for para in flat:
        part = para["part"]
        if texts[part]:
            offsets[part] += 2  # the "\n\n" separator
        start = offsets[part]
        texts[part].append(para["text"])
        offsets[part] += len(para["text"])
        paragraphs.append(
            {
                "text": para["text"],
                "page": para["page"],
                "part": part,
                "section_type": para["section_type"],
                "speaker": para["speaker"],
                "is_footnote": para["is_footnote"],
                "char_start": start,
                "char_end": offsets[part],
            }
        )

    opinions: list[dict[str, Any]] = []
    for para in paragraphs:
        if para["part"] != "opinion":
            continue
        key = (para["section_type"], para["speaker"])
        if opinions and (opinions[-1]["section_type"], opinions[-1]["speaker"]) == key:
            opinions[-1]["end_page"] = para["page"]
            opinions[-1]["n_paragraphs"] += 1
        else:
            opinions.append(
                {
                    "section_type": key[0],
                    "speaker": key[1],
                    "start_page": para["page"],
                    "end_page": para["page"],
                    "n_paragraphs": 1,
                }
            )

    return {
        "syllabus": "\n\n".join(texts["syllabus"]),
        "front_matter": "\n\n".join(texts["front_matter"]),
        "opinion_body": "\n\n".join(texts["opinion"]),
        "boundary": {
            "page": flat[boundary_idx]["page"],
            "paragraph_index": boundary_idx,
            "marker": marker_text,
            "method": method,
        },
        "paragraphs": paragraphs,
        "opinions": opinions,
    }


def normalize_for_matching(text: str) -> str:
    """NFKC-normalize, unify quotes/dashes and collapse whitespace (for loose comparisons)."""
    text = unicodedata.normalize("NFKC", text).replace(_SOFT_HYPHEN, "")
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-",
                                         "—": "-"}))
    return " ".join(text.split())
