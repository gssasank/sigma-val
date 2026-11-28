"""Window building and BM25 retrieval."""

from __future__ import annotations

from sigma_val.retrieval import (
    BM25Retriever,
    approx_token_count,
    build_windows,
    fits_in_model,
    max_window_tokens_for_claim,
)


def _paragraphs(texts_with_meta):
    paras, offset, parts = [], 0, []
    for text, page, section, speaker in texts_with_meta:
        if parts:
            offset += 2
        paras.append({"text": text, "page": page, "section_type": section, "speaker": speaker,
                      "char_start": offset, "char_end": offset + len(text)})
        parts.append(text)
        offset += len(text)
    return paras, "\n\n".join(parts)


def _sentence(i, topic="pagers"):
    return f"Sentence {i} discusses the {topic} issued by the city to its officers. "


MAJORITY = [("".join(_sentence(i) for i in range(k, k + 6)), 1 + k // 12, "majority", "KENNEDY")
            for k in range(0, 60, 6)]
DISSENT = [("".join(_sentence(i, "dissenting view") for i in range(3)), 9, "dissent", "STEVENS")]


def test_windows_slice_source_exactly_and_respect_budget():
    paras, source = _paragraphs(MAJORITY + DISSENT)
    windows = build_windows(paras, source, max_tokens=120)
    assert windows
    for w in windows:
        assert source[w.char_start : w.char_end] == w.text
        assert w.n_tokens <= 120
        assert w.n_tokens == approx_token_count(w.text)


def test_windows_never_cross_opinions_and_overlap():
    paras, source = _paragraphs(MAJORITY + DISSENT)
    windows = build_windows(paras, source, max_tokens=250)
    for w in windows:
        assert ("STEVENS" if w.section_type == "dissent" else "KENNEDY") == w.speaker
        if w.section_type == "majority":
            assert "dissenting view" not in w.text
    majority = [w for w in windows if w.section_type == "majority"]
    assert any(a.char_end > b.char_start for a, b in zip(majority, majority[1:], strict=False))
    assert windows[-1].section_type == "dissent"


def test_long_paragraph_is_split_at_sentences():
    long_text = "".join(_sentence(i) for i in range(40)).rstrip()
    paras, source = _paragraphs([(long_text, 3, "majority", "KENNEDY")])
    windows = build_windows(paras, source, max_tokens=80)
    assert len(windows) > 3
    for w in windows:
        assert w.n_tokens <= 80
        assert w.text.startswith("Sentence")
        assert source[w.char_start : w.char_end] == w.text
    assert windows[0].char_start == 0 and windows[-1].char_end == len(source)


def test_bm25_ranks_relevant_window_first_and_is_deterministic():
    paras, source = _paragraphs([
        ("The officer's pager messages were audited for overage charges.", 1, "majority", "K"),
        ("The Stored Communications Act claim against Arch Wireless was not before the Court.",
         2, "majority", "K"),
        ("The jury found that the chief's purpose was legitimate.", 3, "majority", "K"),
        ("The Ninth Circuit applied a least intrusive means test.", 4, "majority", "K"),
        ("Justice Scalia would not reaffirm the O'Connor framework.", 5, "concurrence", "S"),
    ])
    windows = build_windows(paras, source, max_tokens=20, overlap=False)
    assert len(windows) == 5  # one paragraph per window at this budget
    retriever = BM25Retriever(windows)
    hits = retriever.top_k("Arch Wireless Stored Communications Act", k=2)
    assert hits[0].window.page == 2 and hits[0].score > 0
    assert [h.rank for h in hits] == [1, 2]
    assert retriever.top_k("zzz unrelated", k=3) == retriever.top_k("zzz unrelated", k=3)


def test_premise_claim_fit_in_512():
    claim = "The Ninth Circuit reversed in part."
    budget = max_window_tokens_for_claim(claim)
    premise = "word " * int(budget / 1.3)
    assert fits_in_model(premise, claim)
    assert not fits_in_model("word " * 500, claim)
