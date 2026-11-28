"""Three-way NLI verification with DeBERTa-v3-large.

Evidence direction is fixed: **premise = source passage, hypothesis = generated claim**. A claim
is supported when some retrieved passage entails it and contradicted when some passage
contradicts it.

Label order is read from ``model.config.id2label`` on every load. v0.1 hard-coded
``["contradiction", "neutral", "entailment"]`` for a checkpoint whose ``id2label`` is
``{0: entailment, 1: neutral, 2: contradiction}``, so every reported "contradiction" was the
model's entailment. :func:`resolve_nli_label_indices` exists so that cannot happen again.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
NLI_LABELS = ("entailment", "neutral", "contradiction")

_LABEL_ALIASES = {
    "entailment": "entailment",
    "entails": "entailment",
    "neutral": "neutral",
    "contradiction": "contradiction",
    "contradicts": "contradiction",
}


def resolve_nli_label_indices(id2label: Mapping[Any, str]) -> dict[str, int]:
    """Map ``entailment`` / ``neutral`` / ``contradiction`` to logit indices.

    Labels are normalized (lowercase, stripped). Raises ``ValueError`` unless the mapping holds
    exactly those three classes, e.g. for a binary ``not_entailment`` head or generic
    ``LABEL_0`` names, which would make any hard-coded order a guess.
    """
    resolved: dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        label = _LABEL_ALIASES.get(str(raw_label).strip().lower())
        if label is None:
            raise ValueError(f"Unrecognized NLI label {raw_label!r} in id2label={dict(id2label)}")
        if label in resolved:
            raise ValueError(f"Duplicate NLI label {label!r} in id2label={dict(id2label)}")
        resolved[label] = int(raw_idx)
    missing = set(NLI_LABELS) - set(resolved)
    if missing or len(resolved) != 3:
        raise ValueError(f"id2label={dict(id2label)} lacks NLI labels {sorted(missing)}")
    return resolved


@dataclass
class ClaimVerdict:
    """Aggregate NLI result of one claim against its retrieved passages."""

    claim: str
    label: str
    entailment: float
    contradiction: float
    best_entailment_index: int
    best_contradiction_index: int
    passage: str
    passage_index: int
    per_passage: list[dict[str, float]] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class NLIVerifier:
    """DeBERTa-v3 NLI on GPU in bfloat16 under ``torch.inference_mode()``."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        device: str = "cuda",
        dtype: Any = None,
        batch_size: int = 4,
        max_length: int = 512,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        import torch

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.dtype = dtype if dtype is not None else torch.bfloat16
        if model is None or tokenizer is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=self.dtype)
            model.to(device)
        self.device = device
        self.tokenizer = tokenizer
        self.model = model
        self.model.eval()
        self.label_index = resolve_nli_label_indices(self.model.config.id2label)

    def classify_pairs(
        self, premises: Sequence[str], hypotheses: Sequence[str]
    ) -> list[dict[str, Any]]:
        """Probabilities for each (premise, hypothesis) pair.

        Inputs are truncated ``only_first`` (the premise) to ``max_length`` tokens so the claim
        is never cut; each result reports ``truncated`` when that happened.
        """
        import torch

        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must have the same length")
        results: list[dict[str, Any]] = []
        for start in range(0, len(premises), self.batch_size):
            prem = list(premises[start : start + self.batch_size])
            hyp = list(hypotheses[start : start + self.batch_size])
            full = self.tokenizer(prem, hyp, truncation=False)["input_ids"]
            enc = self.tokenizer(
                prem,
                hyp,
                truncation="only_first",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                logits = self.model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            for row, ids in zip(probs, full, strict=True):
                out: dict[str, Any] = {
                    label: float(row[idx]) for label, idx in self.label_index.items()
                }
                out["label"] = max(NLI_LABELS, key=out.__getitem__)
                out["truncated"] = len(ids) > self.max_length
                results.append(out)
        return results

    def score_claim_against_passages(
        self,
        claim: str,
        passages: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> ClaimVerdict:
        """Score one claim against top-k passages.

        Aggregation: ``entailment = max_p P(entail | p, claim)`` and
        ``contradiction = max_p P(contra | p, claim)``. The label is ``entailment`` when the max
        entailment reaches ``threshold``, else ``contradiction`` when the max contradiction does,
        else ``neutral``. ``passage`` is the passage behind the winning label (the
        max-entailment passage for ``neutral``).
        """
        if not passages:
            raise ValueError("score_claim_against_passages needs at least one passage")
        rows = self.classify_pairs(list(passages), [claim] * len(passages))
        ent = [r["entailment"] for r in rows]
        con = [r["contradiction"] for r in rows]
        best_e = max(range(len(rows)), key=lambda i: (ent[i], -i))
        best_c = max(range(len(rows)), key=lambda i: (con[i], -i))
        if ent[best_e] >= threshold:
            label, win = "entailment", best_e
        elif con[best_c] >= threshold:
            label, win = "contradiction", best_c
        else:
            label, win = "neutral", best_e
        return ClaimVerdict(
            claim=claim,
            label=label,
            entailment=ent[best_e],
            contradiction=con[best_c],
            best_entailment_index=best_e,
            best_contradiction_index=best_c,
            passage=passages[win],
            passage_index=win,
            per_passage=[{k: r[k] for k in NLI_LABELS} for r in rows],
            truncated=[bool(r["truncated"]) for r in rows],
        )

    def benchmark(self, premises: Sequence[str], hypotheses: Sequence[str]) -> dict[str, float]:
        """Run :meth:`classify_pairs` once and report pairs per second."""
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.classify_pairs(premises, hypotheses)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n = float(len(premises))
        return {"pairs": n, "seconds": dt, "pairs_per_second": n / dt}

    def unload(self) -> None:
        """Release the model and return cached VRAM to the driver."""
        import gc

        import torch

        del self.model
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
