"""Field-aware text normalisation shared by the converter and candidate builder.

The policy is deliberately field-aware, not a global replace: a literal such as
``"nan"`` can be serialisation debris in a comment column and a legitimate token in
a gene symbol or document title.  Raw source text is preserved separately in the
candidate schema (``*_raw`` columns); normalisation only decides the value of the
normalised column.
"""
from __future__ import annotations

from typing import Any, Final

import pandas as pd

__all__ = [
    "normalise_text",
    "ARTIFACT_PRONE_FIELDS",
    "SERIALISATION_ARTIFACTS",
]

#: Literal strings that are serialisation artifacts, not source text.
SERIALISATION_ARTIFACTS: Final[frozenset[str]] = frozenset(
    {"nan", "none", "null", "n/a", "na", "nil"}
)

#: Text fields where a placeholder literal is unambiguously serialisation debris.
ARTIFACT_PRONE_FIELDS: Final[frozenset[str]] = frozenset(
    {"activity_comment", "data_validity_comment"}
)


def normalise_text(value: Any, *, field: str) -> str | None:
    """A text value, or None. Field-aware, deterministic, idempotent."""
    if value is None:
        return None
    try:
        if isinstance(value, float) and value != value:  # NaN without importing pandas
            return None
    except (TypeError, ValueError):
        pass
    if value is pd.NA or value is pd.NaT:
        return None
    s = str(value).strip()
    if not s:
        return None
    if field in ARTIFACT_PRONE_FIELDS and s.lower() in SERIALISATION_ARTIFACTS:
        return None
    return s
