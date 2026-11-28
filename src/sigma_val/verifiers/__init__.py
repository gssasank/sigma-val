"""Claim verifiers. Heavy imports (torch, transformers) happen inside the classes."""

from sigma_val.verifiers.minicheck import DEFAULT_MINICHECK_MODEL, MiniCheckVerifier
from sigma_val.verifiers.nli import DEFAULT_NLI_MODEL, NLIVerifier, resolve_nli_label_indices

__all__ = [
    "DEFAULT_MINICHECK_MODEL",
    "DEFAULT_NLI_MODEL",
    "MiniCheckVerifier",
    "NLIVerifier",
    "resolve_nli_label_indices",
]
