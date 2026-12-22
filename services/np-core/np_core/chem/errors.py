"""Chem-layer error taxonomy.

Errors are data, not exceptions, at the API boundary — but inside the pipeline a
typed exception is the cleanest way to abort one compound without aborting the
batch. `ChemErrorCode` values are stable and machine-readable.
"""

from __future__ import annotations

from enum import Enum


class ChemErrorCode(str, Enum):
    EMPTY_INPUT = "EMPTY_INPUT"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    PARSE_FAILED = "PARSE_FAILED"
    SANITIZATION_FAILED = "SANITIZATION_FAILED"
    NO_ATOMS = "NO_ATOMS"
    TOO_LARGE = "TOO_LARGE"
    INCHIKEY_LOOKUP_UNAVAILABLE = "INCHIKEY_LOOKUP_UNAVAILABLE"
    INCHIKEY_NOT_FOUND = "INCHIKEY_NOT_FOUND"
    MULTI_FRAGMENT_UNRESOLVED = "MULTI_FRAGMENT_UNRESOLVED"
    STEREO_UNDEFINED = "STEREO_UNDEFINED"


class ChemError(Exception):
    """A structure-handling failure with a stable code and human message."""

    def __init__(self, code: ChemErrorCode, message: str, detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict:
        return {"code": self.code.value, "message": self.message, "detail": self.detail}

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.code.value}: {self.message}"
