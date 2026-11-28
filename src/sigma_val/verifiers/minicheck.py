"""Binary claim support with MiniCheck-Flan-T5-Large.

Two input formats are available:

``"official"`` (default)
    The format the checkpoint was fine-tuned on, as implemented in the reference code
    (Liyan06/MiniCheck, ``minicheck/inference.py``): input ``"predict: " + doc + </s> + claim``,
    a single decoder step from the pad token, and a softmax over the logits of token ids
    ``3`` (label ``0``, unsupported) and ``209`` (label ``1``, supported). Document chunks are
    aggregated by taking the max support probability.

``"instruction"``
    The LLM-AggreFact natural-language prompt ("Determine whether the provided claim is
    consistent with the corresponding document. ...") scored over the first-token logits of
    ``"Yes"`` vs ``"No"``. The fine-tuned checkpoint was not trained on this prompt, so it is
    kept only for comparison; :meth:`MiniCheckVerifier.label_token_ids` verifies the ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

DEFAULT_MINICHECK_MODEL = "lytang/MiniCheck-Flan-T5-Large"

INSTRUCTION_PROMPT = (
    "Determine whether the provided claim is consistent with the corresponding document. "
    "Consistency in this context implies that all information presented in the claim is "
    "substantiated by the document. If not, it should be considered inconsistent.\n\n"
    "Document: {doc}\n\nClaim: {claim}"
)
# Reference implementation: "3 for no support and 209 for support".
OFFICIAL_LABEL_IDS = {"unsupported": 3, "supported": 209}

PromptStyle = Literal["official", "instruction"]


def build_minicheck_input(doc: str, claim: str, *, style: PromptStyle, eos_token: str) -> str:
    """Model input text for one (document, claim) pair."""
    if style == "official":
        return "predict: " + eos_token.join([doc, claim])
    if style == "instruction":
        return INSTRUCTION_PROMPT.format(doc=doc, claim=claim)
    raise ValueError(f"Unknown MiniCheck prompt style {style!r}")


def resolve_label_token_ids(tokenizer: Any, style: PromptStyle) -> dict[str, int]:
    """Token ids scored for (unsupported, supported), checked against the tokenizer.

    For ``official`` the reference ids 3 and 209 must be the first pieces of ``"0"`` and
    ``"1"``; for ``instruction`` ``"No"`` and ``"Yes"`` must each encode to a single token.
    Raises ``ValueError`` on any mismatch rather than scoring the wrong logits.
    """
    if style == "official":
        zero = tokenizer("0", add_special_tokens=False)["input_ids"]
        one = tokenizer("1", add_special_tokens=False)["input_ids"]
        if zero[0] != OFFICIAL_LABEL_IDS["unsupported"] or one[0] != OFFICIAL_LABEL_IDS[
            "supported"
        ]:
            raise ValueError(
                f"Tokenizer maps '0'->{zero}, '1'->{one}; expected first ids 3 and 209"
            )
        return dict(OFFICIAL_LABEL_IDS)
    ids = {}
    for label, word in (("unsupported", "No"), ("supported", "Yes")):
        pieces = tokenizer(word, add_special_tokens=False)["input_ids"]
        if len(pieces) != 1:
            raise ValueError(f"{word!r} is not a single token: {pieces}")
        ids[label] = pieces[0]
    return ids


class MiniCheckVerifier:
    """MiniCheck-Flan-T5-Large on GPU in bfloat16 under ``torch.inference_mode()``."""

    def __init__(
        self,
        model_name: str = DEFAULT_MINICHECK_MODEL,
        *,
        device: str = "cuda",
        dtype: Any = None,
        batch_size: int = 4,
        max_length: int = 2048,
        prompt_style: PromptStyle = "official",
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        import torch

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.prompt_style = prompt_style
        self.dtype = dtype if dtype is not None else torch.bfloat16
        if model is None or tokenizer is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=self.dtype)
            model.to(device)
        self.device = device
        self.tokenizer = tokenizer
        self.model = model
        self.model.eval()
        self.label_token_ids = resolve_label_token_ids(self.tokenizer, prompt_style)

    def score_pairs(self, docs: Sequence[str], claims: Sequence[str]) -> list[dict[str, Any]]:
        """Support probability for each (document, claim) pair."""
        import torch

        if len(docs) != len(claims):
            raise ValueError("docs and claims must have the same length")
        ids = torch.tensor(
            [self.label_token_ids["unsupported"], self.label_token_ids["supported"]]
        )
        start_id = self.model.config.decoder_start_token_id
        start_id = 0 if start_id is None else int(start_id)
        results: list[dict[str, Any]] = []
        for s in range(0, len(docs), self.batch_size):
            texts = [
                build_minicheck_input(
                    d, c, style=self.prompt_style, eos_token=self.tokenizer.eos_token
                )
                for d, c in zip(docs[s : s + self.batch_size], claims[s : s + self.batch_size],
                                strict=True)
            ]
            enc = self.tokenizer(
                texts,
                max_length=self.max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            decoder_input_ids = torch.full(
                (enc["input_ids"].shape[0], 1), start_id, dtype=torch.long, device=self.device
            )
            with torch.inference_mode():
                logits = self.model(**enc, decoder_input_ids=decoder_input_ids).logits[:, 0, :]
            probs = torch.softmax(logits.float()[:, ids.to(logits.device)], dim=-1).cpu()
            for row in probs:
                p_support = float(row[1])
                results.append(
                    {
                        "supported": p_support,
                        "unsupported": float(row[0]),
                        "label": "supported" if p_support > 0.5 else "unsupported",
                    }
                )
        return results

    def score_claim_against_passages(
        self, claim: str, passages: Sequence[str]
    ) -> dict[str, Any]:
        """Max support probability over passages (the reference chunk aggregation)."""
        if not passages:
            raise ValueError("score_claim_against_passages needs at least one passage")
        rows = self.score_pairs(list(passages), [claim] * len(passages))
        best = max(range(len(rows)), key=lambda i: (rows[i]["supported"], -i))
        return {
            "claim": claim,
            "supported": rows[best]["supported"],
            "label": rows[best]["label"],
            "passage_index": best,
            "passage": passages[best],
            "per_passage": [r["supported"] for r in rows],
        }

    def unload(self) -> None:
        """Release the model and return cached VRAM to the driver."""
        import gc

        import torch

        del self.model
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
