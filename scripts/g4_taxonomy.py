"""Post-hoc grouping of the 37 Gate G4 rejections into five reason categories.

`results/e2/g4_audit_rejections.json` stores each rejection as free text. The grouping below is
a single-coder reading of those reasons, made after G4 and used only to summarise them in
figures and the README. It does not change which items were approved or rejected.
"""

from __future__ import annotations

CATEGORIES: dict[str, str] = {
    "material_fact": "Alters a legally material fact",
    "party_identity": "Changes a party or litigant identity",
    "recoverable": "Original recoverable from, or contradicted by, retained context",
    "outside_record": "Detail outside the factual record (hypothetical or precedent)",
    "invalid_substitute": "Implausible or non-discriminating substitute",
}

CATEGORY_OF: dict[str, str] = {
    # Alters a legally material fact
    "scotus-2005-04-1084": "material_fact",  # three drums -> four casks (count and type)
    "scotus-2009-08-205": "material_fact",  # quoted channel title
    "scotus-2020-18-956": "material_fact",  # licensing counterparty in trial evidence
    "scotus-2020-19-840": "material_fact",  # IRS forms tied to standing
    "scotus-2017-17-43": "material_fact",  # wiretap target identifier
    "scotus-2019-18-1116": "material_fact",  # fund strategy at issue
    "scotus-2019-18-6662": "material_fact",  # controlled substance in ACCA predicates
    "scotus-2020-19-930": "material_fact",  # regulated product in statutory example
    "scotus-2025-24-813": "material_fact",  # oil field tied to alleged violations
    "scotus-2025-24-924": "material_fact",  # badge colour sets escort policy
    "scotus-2025-24-556": "material_fact",  # rounds fired in prosecution account
    # Changes a party or litigant identity
    "scotus-2020-19-123": "party_identity",
    "scotus-2009-08-1322": "party_identity",
    "scotus-2019-18-1048": "party_identity",
    "scotus-2020-19-1231": "party_identity",
    "scotus-2025-24-781": "party_identity",
    "scotus-2025-25-83": "party_identity",
    "scotus-2025-24-983": "party_identity",
    "scotus-2025-24-889": "party_identity",
    "scotus-2025-25-197": "party_identity",
    # Original recoverable from, or contradicted by, retained context
    "scotus-2017-16-1161": "recoverable",
    "scotus-2018-17-647": "recoverable",
    "scotus-2018-17-1717": "recoverable",
    "scotus-2019-18-1334": "recoverable",
    "scotus-2022-21-1086": "recoverable",
    "scotus-2020-20-382": "recoverable",
    "scotus-2022-21-1270": "recoverable",
    "scotus-2025-24-783": "recoverable",
    "scotus-2025-24-7351": "recoverable",
    # Detail outside the factual record
    "scotus-2019-18-556": "outside_record",
    "scotus-2020-20-512": "outside_record",
    "scotus-2020-18-540": "outside_record",
    "scotus-2025-24-109": "outside_record",
    "scotus-2025-25-466": "outside_record",
    # Implausible or non-discriminating substitute
    "scotus-2020-19-292": "invalid_substitute",
    "scotus-2020-19-783": "invalid_substitute",
    "scotus-2025-25-5": "invalid_substitute",
}


def categorise(rejected: list[dict]) -> list[dict]:
    """Attach ``category`` / ``category_label`` to every rejection; fail on any mismatch."""
    ids = [r["case_id"] for r in rejected]
    if sorted(ids) != sorted(CATEGORY_OF):
        missing = sorted(set(ids) - set(CATEGORY_OF))
        extra = sorted(set(CATEGORY_OF) - set(ids))
        raise ValueError(f"G4 taxonomy out of sync: uncoded={missing}, stale={extra}")
    return [{**r, "category": CATEGORY_OF[r["case_id"]],
             "category_label": CATEGORIES[CATEGORY_OF[r["case_id"]]]} for r in rejected]
