"""Offline Layer A evidence proof: frozen raw records, identity resolution, audit report.

This package is deliberately separate from the legacy `np_core.api`, `np_core.evidence`,
`np_core.profile`, `np_core.models`, `np_core.store`, and `np_core.db` paths. It reads only
frozen files (the ChEMBL activity cache and the candidate population index) and never opens a
database or network connection.

Two source roles are kept strictly separate:

* the **frozen cache** is the raw source of experimental records;
* the **candidate artifact** is a population/disposition index joined to raw records by
  ``activity_id``.
"""

from __future__ import annotations

__all__ = [
    "FROZEN_SOURCE_VERSION",
    "IDENTITY_POLICY_VERSION",
]

#: Version of the adapter that maps frozen cache payloads and candidate metadata to Layer A
#: records. Bump with any change to field mapping, join, or provenance shape.
FROZEN_SOURCE_VERSION = "layer-a-source-v2"

#: Version of the identity resolution rules. Bump when observations or state transitions change.
IDENTITY_POLICY_VERSION = "layer-a-identity-v3"
