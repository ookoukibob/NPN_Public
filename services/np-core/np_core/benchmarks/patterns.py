"""A small helper providing the LIKE patterns a stratified cohort query needs.

Patterns are built here, in Python, and bound as parameters. They cannot be literals in the SQL file
because psycopg treats a bare '%' as a placeholder and only honours '%%' when NO parameters are
passed - so a query that takes parameters cannot contain a literal percent at all.
"""
from __future__ import annotations

PCT = "%"


def kcnh2_patterns() -> dict[str, str]:
    """LIKE patterns classifying a KCNH2 assay description into an assay-context stratum."""
    return {
        "pat_displacement_1": f"{PCT}displac{PCT}",
        "pat_displacement_2": f"{PCT}radioligand{PCT}",
        "pat_displacement_3": f"{PCT}binding assay{PCT}",
        "pat_functional_1": f"{PCT}inhibit{PCT}",
        "pat_functional_2": f"{PCT}block{PCT}",
        "pat_functional_3": f"{PCT}patch clamp{PCT}",
        "pat_functional_4": f"{PCT}current{PCT}",
        "pat_functional_5": f"{PCT}flux{PCT}",
        "pat_cyp_1": f"{PCT}cyp{PCT}",
        "pat_cyp_2": f"{PCT}cytochrome{PCT}",
    }


def cohort_params(snapshot_id: str, **extra) -> dict:
    """Parameters for a stratified cohort query: patterns plus the snapshot and any overrides."""
    p = kcnh2_patterns()
    p["snapshot_id"] = snapshot_id
    p.setdefault("assay_context", None)
    p.update(extra)
    return p
