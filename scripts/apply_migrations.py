"""Apply the canonical migrations in order, against NPN_DATABASE_URL.

Idempotent in the sense that matters: each migration file is applied in filename order, and the script
refuses to continue if one fails. It does not attempt to track "already applied" state, because the
migrations themselves are written to be re-runnable against a fresh schema and a partially-migrated database
should be reported, not silently patched.

CI uses this to build a schema-only database. It is deliberately not a migration framework: the project has
three migrations and a fixed order, and inventing version tracking would be a larger change than the problem
warrants.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MIGRATIONS = REPO / "services" / "np-core" / "sql" / "migrations"


def main() -> int:
    url = os.environ.get("NPN_DATABASE_URL")
    if not url:
        print("NPN_DATABASE_URL is not set", file=sys.stderr)
        return 2

    import psycopg

    files = sorted(MIGRATIONS.glob("*.sql"))
    if not files:
        print(f"no migrations found in {MIGRATIONS}", file=sys.stderr)
        return 2

    print(f"{len(files)} migration(s) available; target database {url.rsplit('/', 1)[-1]}")

    def already_migrated() -> tuple[bool, int | None]:
        """(schema_version exists, version value) for an existing schema."""
        try:
            with psycopg.connect(url, connect_timeout=5) as c, c.cursor() as cur:
                cur.execute("SELECT to_regclass('npn.schema_version')")
                if cur.fetchone()[0] is None:
                    return False, None
                cur.execute("SELECT version FROM npn.schema_version "
                            "ORDER BY applied_at DESC LIMIT 1")
                row = cur.fetchone()
                return True, (row[0] if row else None)
        except Exception:  # noqa: BLE001
            return False, None

    had_version, current_version = already_migrated()
    if had_version:
        print(f"already migrated: schema_version = {current_version}")
        print("no action taken (a migrated database is the expected state for a long-lived instance)")
        return 0

    with psycopg.connect(url, connect_timeout=5) as conn, conn.cursor() as cur:
        for f in files:
            body = f.read_text(encoding="utf-8")
            try:
                cur.execute(body)
                conn.commit()
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                msg = str(exc).splitlines()[0]
                if "already exists" in msg:
                    # Partial prior state: some objects exist but no version row was recorded.
                    print(f"PARTIAL SCHEMA at {f.name}: {msg}", file=sys.stderr)
                    print("the database is neither empty nor migrated; refusing to continue",
                          file=sys.stderr)
                    return 1
                print(f"FAILED {f.name}: {msg}", file=sys.stderr)
                return 1
            print(f"  ok {f.name}")

        cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='npn' ORDER BY 1")
        tables = [r[0] for r in cur.fetchall()]
        cur.execute(
            "SELECT count(*) FROM information_schema.table_constraints WHERE constraint_schema='npn'")
        constraints = cur.fetchone()[0]
        cur.execute("SELECT to_regclass('npn.schema_version')")
        has_version = cur.fetchone()[0] is not None
        version = None
        if has_version:
            cur.execute("SELECT version FROM npn.schema_version ORDER BY applied_at DESC LIMIT 1")
            row = cur.fetchone()
            version = row[0] if row else None

    print(f"\ntables   : {len(tables)}")
    print(f"constraints: {constraints}")
    print(f"schema_version: {version}")

    if len(tables) < 10:
        print("unexpectedly few tables after migration", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
