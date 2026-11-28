"""Counterfactual entity patching: completeness, normalization and exact reversibility."""

from __future__ import annotations

import pytest

from sigma_val.counterfactual import (
    CounterfactualError,
    CounterfactualSpec,
    apply_counterfactual,
    count_alias_hits,
    reverse_patch,
    sha256_text,
)

OPINION = (
    "QUON v. ARCH WIRELESS\n\n"
    "The City’s contract with its service provider, Arch Wireless Operating Company, set a "
    "monthly limit. After Arch\nWireless provided transcripts, Arch Wireless’s records were "
    "reviewed. See Quon v. Arch Wire-\nless Operating Co., 529 F. 3d 892.\n\n"
    "1 Arch Wire­less verified that the City was the subscriber; Arch Wireless' role "
    "ended there.\n\n"
    "JUSTICE SCALIA, concurring. The ARCH WIRELESS issue is not before us; ﬁne."
)
SPEC = CounterfactualSpec(
    case_id="1 Ontario v. Quon",
    aliases={
        "Arch Wireless Operating Company": "Bellmont Paging Operating Company",
        "Arch Wireless Operating Co.": "Bellmont Paging Operating Co.",
        "Arch Wireless": "Bellmont Paging",
    },
    expected_replacements=8,
)


def test_all_variants_replaced_and_round_trip():
    result = apply_counterfactual(OPINION, SPEC)
    assert result.n_replacements == 8
    assert result.residual_hits == 0
    assert count_alias_hits(result.patched_text, list(SPEC.aliases)) == 0
    patched = result.patched_text
    assert "QUON v. BELLMONT PAGING" in patched  # all-caps header keeps its styling
    assert "Bellmont Paging Operating Company, set" in patched  # longest alias wins
    assert "Bellmont Paging’s records" in patched  # possessive suffix kept outside the span
    assert "Bellmont Paging' role" in patched
    assert "Bellmont Paging Operating Co., 529" in patched  # across a hyphenated line break
    assert "1 Bellmont Paging verified" in patched  # across a soft hyphen (footnote)
    assert "The BELLMONT PAGING issue" in patched  # separate opinion
    assert "ﬁne" in patched  # untouched text keeps its original bytes
    restored = reverse_patch(patched, result)
    assert restored == OPINION
    assert sha256_text(restored) == result.original_sha256


def test_expected_count_mismatch_raises():
    spec = CounterfactualSpec("x", {"Arch Wireless": "Bellmont Paging"}, expected_replacements=3)
    with pytest.raises(CounterfactualError, match="expected 3"):
        apply_counterfactual(OPINION, spec)


def test_substitute_already_in_source_raises():
    spec = CounterfactualSpec("x", {"Arch Wireless": "City"})
    with pytest.raises(CounterfactualError, match="already occurs"):
        apply_counterfactual(OPINION, spec)


def test_residual_alias_raises_when_replacement_contains_alias():
    spec = CounterfactualSpec("x", {"Arch": "Arch Wireless Corp"})
    with pytest.raises(CounterfactualError):
        apply_counterfactual("Arch provided the pagers.", spec)


def test_word_boundaries_respected():
    spec = CounterfactualSpec("x", {"Quon": "Rivera"}, expected_replacements=1)
    result = apply_counterfactual("Quon sued. Quonset huts are unrelated.", spec)
    assert result.patched_text == "Rivera sued. Quonset huts are unrelated."


def test_ligature_alias_is_found():
    spec = CounterfactualSpec("x", {"Scharf": "Larsen"}, expected_replacements=2)
    result = apply_counterfactual("Chief Scharf and Chief Sc­harf.", spec)
    assert result.patched_text == "Chief Larsen and Chief Larsen."
    spec2 = CounterfactualSpec("x", {"office": "bureau"}, expected_replacements=1)
    assert apply_counterfactual("the oﬃce closed", spec2).patched_text == "the bureau closed"


def test_reverse_patch_rejects_modified_text():
    result = apply_counterfactual(OPINION, SPEC)
    with pytest.raises(CounterfactualError):
        reverse_patch(result.patched_text + " ", result)
