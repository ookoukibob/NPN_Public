"""Separating what an operator needs from what a client may see.

A raised exception is two different things at once. To an operator it is a traceback with a
filesystem path, a library version and a line number. To a client it is one fact: *this failed,
in this category*. Publishing the first to serve the second leaked
``/home/<user>/…/model.pkl`` and ``D:\\Coding\\…\\artifact.joblib`` through `/api/health`,
`/api/models` and the failure records on every prediction route — measured as 17 distinct hits
by the Phase 3.3.1 review.

This module is the single place that decides the split:

* :func:`describe` returns an :class:`ExceptionDescription` — a **stable public code**, a safe
  human description, the exception class name, and the raw message kept separate so it can go to
  a log and nowhere else.
* :func:`log_exception` writes the full detail to the module logger.

The raw message is never returned in a public document, and never copied into `model_status`,
because that object is projected into `/api/health` and `/api/models`.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("np_core.diagnostics")

#: The only exception type names that may appear in a public document.
#:
#: Workstream C. `type(error).__name__[:64]` was truncation, not validation: Python lets a class
#: be created with any name, including one containing an absolute path or a control character, so
#: truncating 64 characters of an attacker-chosen name still publishes attacker-chosen text.
#: Public failure codes. Stable strings a client may branch on; adding one is an API change.
CODE_ADAPTER_EXECUTION_FAILED = "adapter_execution_failed"
CODE_ARTIFACT_MISSING = "artifact_missing"
CODE_ARTIFACT_LOAD_FAILED = "artifact_load_failed"
CODE_ARTIFACT_INCOMPATIBLE = "artifact_incompatible"
CODE_MODEL_UNAVAILABLE = "model_unavailable"
CODE_SERIALIZATION_FAILED = "serialization_failed"
CODE_CORE_SEMANTICS_INVALID = "core_semantics_invalid"
CODE_INTERNAL_ERROR = "internal_error"

#: Real exception **classes** → public code.
#:
#: Phase 3.3.3 replaced a dict keyed on `type(error).__name__`. A name is a claim, not a fact:
#: `type("FileNotFoundError", (Exception,), {})` is not a `FileNotFoundError`, but under the old
#: mapping it was published as `artifact_missing` together with "the model artifact is not present
#: on this deployment" — a false statement about a loaded artifact, produced by an attacker-chosen
#: string. Lookup is by class identity via `isinstance`, so a subclass of a real exception keeps
#: its parent's classification while a merely same-named class does not.
_EXCEPTION_CODES: tuple[tuple[type[BaseException], str], ...] = (
    # **§10 Phase 3.3.4.** Only exceptions whose *meaning* is stable across every call site stay
    # here. `ValueError`, `KeyError`, `TypeError` and `AttributeError` were removed: a `ValueError`
    # from a numerical routine, an input parser and a corrupted artifact are three different public
    # facts, and the class alone cannot tell them apart.
    #
    # Verified in this environment: `numpy.linalg.LinAlgError` and `json.JSONDecodeError` are both
    # `ValueError` subclasses. Keeping `ValueError -> artifact_incompatible` therefore published
    # "the model artifact is not compatible with this build" for a singular matrix during
    # inference and for a malformed calibration file — false statements about a loaded artifact.
    #
    # Call sites that *know* the context pass `code=` explicitly; that override still wins.
    (FileNotFoundError, CODE_ARTIFACT_MISSING),
    (NotADirectoryError, CODE_ARTIFACT_MISSING),
    (PermissionError, CODE_ARTIFACT_LOAD_FAILED),
    (IsADirectoryError, CODE_ARTIFACT_LOAD_FAILED),
    (pickle.UnpicklingError, CODE_ARTIFACT_LOAD_FAILED),
    (EOFError, CODE_ARTIFACT_LOAD_FAILED),
)

#: Exceptions that are never allowed to claim an artifact category, even by subclass relationship,
#: because their meaning is contextual. Listed for documentation and asserted by a test.
CONTEXTUAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    ArithmeticError,
)


#: Real exception **classes** that may be named in a public `error_type`.
#:
#: Keyed on identity, not on `__name__`. A dynamically created class called `ValueError` is not a
#: `ValueError` and does not get to say it is.
SAFE_PUBLIC_TYPE_CLASSES: tuple[type[BaseException], ...] = (
    ArithmeticError, AssertionError, AttributeError, BufferError, EOFError, FileExistsError,
    FileNotFoundError, FloatingPointError, ImportError, IndexError, IsADirectoryError, KeyError,
    LookupError, MemoryError, ModuleNotFoundError, NotADirectoryError, NotImplementedError,
    OSError, OverflowError, PermissionError, RecursionError, RuntimeError, StopIteration,
    TimeoutError, TypeError, UnicodeDecodeError, UnicodeEncodeError, ValueError, ZeroDivisionError,
)

#: The public names of the classes above, derived from the classes themselves so the two cannot
#: drift. `Exception` is included as the base case.
SAFE_PUBLIC_TYPE_NAMES: frozenset[str] = frozenset(
    {cls.__name__ for cls in SAFE_PUBLIC_TYPE_CLASSES} | {"Exception"}
)

#: The public type used for anything not recognised. Deliberately generic: a client that branches
#: on `error_type` must not be able to be told an arbitrary string.
PUBLIC_TYPE_FALLBACK = "Exception"

#: Safe human descriptions, one per code. Deliberately generic: the value of a description to a
#: client is *which category*, and the category is already the code.
_DESCRIPTIONS: dict[str, str] = {
    CODE_ADAPTER_EXECUTION_FAILED: "the model raised while computing this prediction",
    CODE_ARTIFACT_MISSING: "the model artifact is not present on this deployment",
    CODE_ARTIFACT_LOAD_FAILED: "the model artifact could not be loaded",
    CODE_ARTIFACT_INCOMPATIBLE: "the model artifact is not compatible with this build",
    CODE_MODEL_UNAVAILABLE: "the model is not available for this request",
    CODE_SERIALIZATION_FAILED: "the response could not be serialised",
    CODE_CORE_SEMANTICS_INVALID: "the record's core semantics could not be verified",
    CODE_INTERNAL_ERROR: "an internal error occurred",
}


@dataclass(frozen=True)
class ExceptionDescription:
    """The public half and the internal half of one exception, held apart.

    ``public_message`` contains no raw exception text. ``internal_message`` contains the raw
    text and is only ever passed to :func:`log_exception`.
    """

    error_type: str
    code: str
    public_message: str
    internal_message: str

    def to_public_dict(self) -> dict[str, Any]:
        """Only what a client may see. There is deliberately no raw-message key."""
        return {
            "error_type": self.error_type,
            "error_code": self.code,
            "error": self.public_message,
        }


def describe(error: Any, *, code: str | None = None) -> ExceptionDescription:
    """Split one exception into a public description and an internal message.

    ``code`` overrides the class-derived mapping when the caller knows the category better than
    the exception type does — an adapter crash inside `predict` is
    `adapter_execution_failed` whatever class it raised.

    Classification uses **class identity**, not the class's name. A caller cannot obtain
    `artifact_missing` by naming its exception `FileNotFoundError`: that name is a string, and a
    string is not a type.

    **This function must not raise.** It runs inside `except` handlers, so a hostile exception
    whose ``__str__`` raises would turn a handled failure into a 500. Every access is guarded.
    """
    try:
        is_exception = isinstance(error, BaseException)
        real_class = type(error) if is_exception else Exception
        real_name = real_class.__name__
    except Exception:  # pragma: no cover - a metaclass that raises
        is_exception, real_class, real_name = False, Exception, "Exception"

    try:
        raw = str(error)
    except Exception:
        raw = "<unprintable exception>"

    if code is not None:
        resolved = code
    elif is_exception:
        resolved = CODE_INTERNAL_ERROR
        for cls, mapped in _EXCEPTION_CODES:
            if isinstance(error, cls):
                resolved = mapped
                break
    else:
        resolved = CODE_INTERNAL_ERROR

    public_type = PUBLIC_TYPE_FALLBACK
    if is_exception:
        for cls in SAFE_PUBLIC_TYPE_CLASSES:
            if real_class is cls:
                public_type = cls.__name__
                break
        else:
            # A genuine subclass of an allowlisted type is not allowlisted by inheritance: it has
            # its own name, and that name is not one we have agreed to publish.
            public_type = PUBLIC_TYPE_FALLBACK

    # **F11.** `f"{real_name}: {raw}"` calls `__format__` on an object whose `__str__` already
    # succeeded, but a hostile class can implement `__format__` to raise. That turned a handled
    # adapter failure into `POST /api/profile` returning 500. Joined with `+` instead.
    try:
        internal = str(real_name) + ": " + str(raw)
    except Exception:  # pragma: no cover - defensive
        internal = "<unprintable exception>"
    return ExceptionDescription(
        error_type=public_type,
        code=resolved,
        public_message=_DESCRIPTIONS.get(resolved, _DESCRIPTIONS[CODE_INTERNAL_ERROR]),
        internal_message=internal,
    )


def log_exception(
    description: ExceptionDescription,
    *,
    where: str,
    error: Any = None,
) -> None:
    """Record the full detail internally. A logging failure must not fail the request."""
    try:
        if error is not None and isinstance(error, BaseException):
            logger.warning(
                "%s failed (%s): %s", where, description.code, description.internal_message,
                exc_info=error,
            )
        else:
            logger.warning(
                "%s failed (%s): %s", where, description.code, description.internal_message
            )
    except Exception:  # pragma: no cover - logging must never break a request
        pass
