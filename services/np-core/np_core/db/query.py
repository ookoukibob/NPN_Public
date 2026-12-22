"""Canonical SQL query layer: the single source of truth for structured data access.

Every consumer - export, audit, split generation, training - must go through this module. Its job is
to make reimplementing a scientific rule in Python unnecessary AND inconvenient: if the cohort you
want is not here, you add a versioned SQL file here rather than filtering a DataFrame somewhere else.

Design rules (from the project's SQL-first addendum):

  * Queries are files under `services/np-core/sql/queries/`, committed and hashed.
  * Parameters are bound, never interpolated.
  * The query name, version, file hash and snapshot are returned alongside the data, so an artifact
    can record exactly which definition produced it.
  * Read-only by default. Writes are confined to the ingestion module.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

SQL_ROOT = Path(__file__).resolve().parents[2] / "sql"
QUERY_ROOT = SQL_ROOT / "queries"


class QueryError(RuntimeError):
    """A canonical query could not be read, hashed or executed."""


@dataclass(frozen=True)
class QueryResult:
    """A query's rows plus the provenance needed to record which definition produced them."""

    name: str
    version: str | None
    sql_path: str
    sql_sha256: str
    parameters: dict[str, Any]
    frame: pd.DataFrame
    rows_returned: int = field(default=0)

    def provenance(self) -> dict[str, Any]:
        return {
            "query_name": self.name,
            "query_version": self.version,
            "sql_path": self.sql_path,
            "sql_sha256": self.sql_sha256,
            "parameters": self.parameters,
            "rows_returned": self.rows_returned,
        }


def _database_url() -> str:
    url = os.environ.get("NPN_DATABASE_URL")
    if not url:
        raise QueryError(
            "NPN_DATABASE_URL is not set. Example:\n"
            "  $env:NPN_DATABASE_URL='postgresql://npn@127.0.0.1:5433/npn'\n"
            "Credentials are never hardcoded and never committed."
        )
    return url


def query_path(name: str) -> Path:
    p = QUERY_ROOT / f"{name}.sql"
    if not p.exists():
        raise QueryError(
            f"canonical query not found: {p}\n"
            f"Add it under services/np-core/sql/queries/ rather than filtering in Python."
        )
    return p


def canonical_sql_bytes(path: Path) -> bytes:
    """The bytes a query hash is computed over: LF-normalised UTF-8.

    A raw-bytes hash is platform-dependent. On Windows the checkout carries CRLF while the committed
    blob carries LF, so the same query hashed to 55c8abf0 locally and 6d57d98c in the manifest -
    a frozen dataset could never be re-verified against its own recorded query hash. Normalising
    makes the hash a statement about the SQL, not about the checkout.
    """
    return path.read_bytes().replace(b"\r\n", b"\n")


def query_sha256(name: str) -> str:
    return hashlib.sha256(canonical_sql_bytes(query_path(name))).hexdigest()


def parse_query_header(sql: str) -> dict[str, str]:
    """Read `-- @version:` and `-- @description:` from the file header.

    The header makes the version auditable from the file itself rather than from a filename that a
    later edit could leave stale.
    """
    meta: dict[str, str] = {}
    for line in sql.splitlines()[:30]:
        line = line.strip()
        if not line.startswith("--"):
            continue
        body = line.lstrip("-").strip()
        for key in ("version", "description", "consumer", "scintilla"):
            prefix = f"@{key}:"
            if body.lower().startswith(prefix):
                meta[key] = body[len(prefix):].strip()
    return meta


def run_query(name: str, params: dict[str, Any] | None = None, *, read_only: bool = True) -> QueryResult:
    """Execute a named canonical query and return its rows with provenance.

    Only `%(name)s` placeholders are supported, which psycopg binds server-side. No string
    interpolation of values occurs anywhere in this module.
    """
    import psycopg

    path = query_path(name)
    sql = path.read_text(encoding="utf-8")
    meta = parse_query_header(sql)
    params = params or {}

    with psycopg.connect(_database_url(), autocommit=False) as conn:
        if read_only:
            conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(sql, params)
            if cur.description is None:
                raise QueryError(f"query {name} returned no result set")
            cols = [d.name for d in cur.description]
            rows = cur.fetchall()

    frame = pd.DataFrame(rows, columns=cols)
    return QueryResult(
        name=name,
        version=meta.get("version"),
        sql_path=str(path.relative_to(SQL_ROOT.parents[1])),
        sql_sha256=hashlib.sha256(canonical_sql_bytes(path)).hexdigest(),
        parameters=params,
        frame=frame,
        rows_returned=len(frame),
    )


def scalar(name: str, params: dict[str, Any] | None = None) -> Any:
    """A single value, for accounting checks."""
    r = run_query(name, params)
    if r.frame.empty:
        return None
    return r.frame.iloc[0, 0]
