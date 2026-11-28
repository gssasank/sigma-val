"""NLI label handling and evidence direction, with a stub model (no downloads)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sigma_val.verifiers.nli import NLIVerifier, resolve_nli_label_indices

MORITZ_ID2LABEL = {0: "entailment", 1: "neutral", 2: "contradiction"}
ROBERTA_ID2LABEL = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}


def test_resolve_moritzlaurer_order():
    assert resolve_nli_label_indices(MORITZ_ID2LABEL) == {
        "entailment": 0,
        "neutral": 1,
        "contradiction": 2,
    }


def test_resolve_uppercase_reversed_order_and_string_keys():
    assert resolve_nli_label_indices({str(k): v for k, v in ROBERTA_ID2LABEL.items()}) == {
        "contradiction": 0,
        "neutral": 1,
        "entailment": 2,
    }


@pytest.mark.parametrize(
    "bad",
    [
        {0: "entailment", 1: "not_entailment"},
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
        {0: "entailment", 1: "entailment", 2: "contradiction"},
    ],
)
def test_resolve_rejects_ambiguous_heads(bad):
    with pytest.raises(ValueError):
        resolve_nli_label_indices(bad)


class StubTokenizer:
    """Records (premise, hypothesis) pairs and returns one fake token per word."""

    def __init__(self):
        self.calls: list[tuple[list[str], list[str]]] = []

    def __call__(self, premises, hypotheses, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            self.calls.append((list(premises), list(hypotheses)))
            n = len(premises)
            return {"input_ids": torch.ones((n, 4), dtype=torch.long),
                    "attention_mask": torch.ones((n, 4), dtype=torch.long)}
        return {"input_ids": [[0] * (len(p.split()) + len(h.split()) + 3)
                              for p, h in zip(premises, hypotheses, strict=True)]}


class StubModel(torch.nn.Module):
    """Returns logits from a table keyed by (premise, hypothesis) in *true* label space."""

    def __init__(self, id2label, table, tokenizer):
        super().__init__()
        self.config = SimpleNamespace(id2label=id2label)
        self.table = table
        self.tokenizer = tokenizer
        label2id = {v.lower(): int(k) for k, v in id2label.items()}
        self.label2id = label2id

    def forward(self, input_ids, attention_mask):
        premises, hypotheses = self.tokenizer.calls[-1]
        rows = []
        for p, h in zip(premises, hypotheses, strict=True):
            target = self.table[(p, h)]
            logits = torch.full((3,), -4.0)
            logits[self.label2id[target]] = 4.0
            rows.append(logits)
        return SimpleNamespace(logits=torch.stack(rows))


def make_verifier(id2label, table):
    tok = StubTokenizer()
    model = StubModel(id2label, table, tok)
    return NLIVerifier(model=model, tokenizer=tok, device="cpu", dtype=torch.float32,
                       batch_size=2), tok


@pytest.mark.parametrize("id2label", [MORITZ_ID2LABEL, ROBERTA_ID2LABEL])
def test_labels_follow_id2label_not_position(id2label):
    table = {("P", "entailed"): "entailment", ("P", "contra"): "contradiction",
             ("P", "other"): "neutral"}
    nli, _ = make_verifier(id2label, table)
    rows = nli.classify_pairs(["P", "P", "P"], ["entailed", "contra", "other"])
    assert [r["label"] for r in rows] == ["entailment", "contradiction", "neutral"]
    assert rows[0]["entailment"] > 0.99
    assert abs(sum(rows[1][k] for k in ("entailment", "neutral", "contradiction")) - 1) < 1e-6


def test_premise_is_source_and_hypothesis_is_claim():
    table = {("source passage", "claim"): "entailment"}
    nli, tok = make_verifier(MORITZ_ID2LABEL, table)
    nli.score_claim_against_passages("claim", ["source passage"])
    premises, hypotheses = tok.calls[-1]
    assert premises == ["source passage"]
    assert hypotheses == ["claim"]


def test_score_claim_aggregates_max_over_passages():
    table = {
        ("p0", "c"): "neutral",
        ("p1", "c"): "contradiction",
        ("p2", "c"): "entailment",
    }
    nli, _ = make_verifier(MORITZ_ID2LABEL, table)
    verdict = nli.score_claim_against_passages("c", ["p0", "p1", "p2"])
    assert verdict.label == "entailment"
    assert verdict.passage == "p2" and verdict.passage_index == 2
    assert verdict.best_contradiction_index == 1
    assert verdict.contradiction > 0.99
    assert len(verdict.per_passage) == 3


def test_score_claim_contradiction_and_neutral():
    table = {("p0", "c"): "neutral", ("p1", "c"): "contradiction"}
    nli, _ = make_verifier(MORITZ_ID2LABEL, table)
    assert nli.score_claim_against_passages("c", ["p0", "p1"]).label == "contradiction"
    nli2, _ = make_verifier(MORITZ_ID2LABEL, {("p0", "c"): "neutral"})
    assert nli2.score_claim_against_passages("c", ["p0"]).label == "neutral"


def test_truncation_flag_reports_long_premise():
    nli, _ = make_verifier(MORITZ_ID2LABEL, {("w " * 600, "c"): "neutral"})
    row = nli.classify_pairs(["w " * 600], ["c"])[0]
    assert row["truncated"] is True


def test_unload_drops_model():
    nli, _ = make_verifier(MORITZ_ID2LABEL, {})
    nli.unload()
    assert nli.model is None
