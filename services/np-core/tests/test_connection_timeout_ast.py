"""§1: `from psycopg import *` made a bare `connect(...)` invisible to the audit.

AST represents a wildcard import as an alias whose name is `"*"`. `_psycopg_names()` never put it in
`functions`, and `_scan_file()` only inspected bare names already in `functions` plus `.connect` attributes.
So:

    from psycopg import *
    connect(url)              # no timeout, invisible

produced NO record at all - not bounded, not unbounded, not unresolved. The audit passed while the call
existed. Silent omission is the worst failure mode available to a scanner.

WHAT THIS DOES

A wildcard import from psycopg is an UNSUPPORTED import form. The file is recorded as `unresolved_import` and
fails the audit, whether or not a call is currently visible - because the binding set cannot be determined
statically, so "no call found" is not evidence that no call exists.

This is deliberately not an exception: exceptions are only for declared non-PostgreSQL drivers with a file,
driver and reason.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOTS = (ROOT / "scripts", ROOT / "services" / "np-core" / "tests")

TIMEOUT_VALUE = 5

EXCEPTIONS: list[dict] = [
    {
        "file": "scripts/recount_drd2.py",
        "driver": "sqlite3",
        "reason": "reads a local DRD2 SQLite scratch DB; sqlite3.connect has no connect_timeout",
    },
    {
        "file": "scripts/verify_baseline.py",
        "driver": "sqlite3",
        "reason": "opens the DRD2 SQLite baseline read-only via URI; not a PostgreSQL connection",
    },
]


def _relposix(p: Path) -> str:
    """Repository-relative POSIX path, so registry keys match on every platform."""
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _psycopg_names(tree: ast.Module) -> tuple[set[str], set[str], list[str]]:
    """Return (module_aliases, function_names, unsupported_imports).

    `unsupported_imports` lists import forms that cannot be resolved statically. A wildcard import from
    psycopg binds an unknown set of names, so any bare call in that file could be psycopg.connect.
    """
    modules: set[str] = set()
    functions: set[str] = set()
    unsupported: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "psycopg":
                    modules.add(alias.asname or "psycopg")
                elif alias.name.startswith("psycopg."):
                    unsupported.append(f"import {alias.name} (submodule import)")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "psycopg" or (node.module or "").startswith("psycopg."):
                for alias in node.names:
                    if alias.name == "*":
                        unsupported.append("from psycopg import * (wildcard)")
                    elif alias.name == "connect":
                        functions.add(alias.asname or "connect")
                    else:
                        unsupported.append(f"from psycopg import {alias.name}")

    # One level of static aliasing, iterative so chains resolve.
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
                continue
            tgt = node.targets[0]
            if not isinstance(tgt, ast.Name):
                continue
            val = node.value
            if isinstance(val, ast.Name):
                if val.id in modules and tgt.id not in modules:
                    modules.add(tgt.id)
                    changed = True
                if val.id in functions and tgt.id not in functions:
                    functions.add(tgt.id)
                    changed = True
            elif (isinstance(val, ast.Attribute) and val.attr == "connect"
                  and isinstance(val.value, ast.Name) and val.value.id in modules):
                if tgt.id not in functions:
                    functions.add(tgt.id)
                    changed = True

    return modules, functions, unsupported


def _classify_call(node: ast.Call, modules: set[str], functions: set[str]):
    """('psycopg'|driver_name|None, detail) for one connect() call."""
    func = node.func

    if isinstance(func, ast.Name):
        if func.id in functions:
            return "psycopg", f"imported connect alias {func.id!r}"
        if func.id == "connect":
            # A bare `connect` that is NOT a resolved psycopg alias. It could come from a wildcard import,
            # so it cannot be proven to be something else.
            return None, ("bare connect() with no resolvable binding - possibly a psycopg wildcard import")
        if func.id in modules:
            return None, f"{func.id!r} is the psycopg module, not a connect function"
        return None, f"unresolved bare call to {func.id!r} - cannot prove it is not psycopg"

    if isinstance(func, ast.Attribute) and func.attr == "connect":
        recv = func.value
        if isinstance(recv, ast.Name):
            if recv.id in modules:
                return "psycopg", f"module alias {recv.id!r}"
            return recv.id, f"driver {recv.id!r}"
        return ast.unparse(recv), f"receiver {ast.unparse(recv)!r}"

    return None, "not a connect() call"


def _timeout_verdict(node: ast.Call) -> tuple[bool, str, int | None]:
    """(ok, why, value) for the connect_timeout argument of one call."""
    if any(k.arg is None for k in node.keywords):
        return False, "**kwargs splat: the timeout cannot be verified statically", None

    timeouts = [k for k in node.keywords if k.arg == "connect_timeout"]
    if not timeouts:
        return False, "no connect_timeout keyword", None
    if len(timeouts) > 1:
        return False, "duplicate connect_timeout keyword", None

    value = timeouts[0].value
    if isinstance(value, ast.Constant) and isinstance(value.value, bool):
        return False, f"connect_timeout is the bool {value.value!r}, not an integer", None
    if not (isinstance(value, ast.Constant) and isinstance(value.value, int)):
        return False, f"connect_timeout is not a literal int: {ast.unparse(value)}", None

    if value.value != TIMEOUT_VALUE:
        return False, f"connect_timeout is {value.value}, expected {TIMEOUT_VALUE}", value.value
    return True, "", value.value


def _scan_file(p: Path) -> list[dict]:
    """Every connect() call in one file, plus any unsupported psycopg import form."""
    records: list[dict] = []
    rel = _relposix(p)

    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return [{"file": rel, "line": 0, "call": "<unparseable>", "timeout": None,
                 "status": "unresolved", "why": f"SyntaxError: {exc}", "driver": "?"}]

    modules, functions, unsupported = _psycopg_names(tree)

    # An unresolvable import fails the file regardless of whether a call is currently visible.
    for detail in unsupported:
        line = next((n.lineno for n in ast.walk(tree)
                     if isinstance(n, (ast.Import, ast.ImportFrom))
                     and _import_text(n) == detail or detail in _import_text(n)), 0)
        records.append({"file": rel, "line": line, "call": detail, "timeout": None,
                        "status": "unresolved_import", "driver": "psycopg", "why": detail})

    for node in ast.walk(tree):
        is_attr_connect = (isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Attribute)
                           and node.func.attr == "connect")
        is_alias_call = (isinstance(node, ast.Call)
                         and isinstance(node.func, ast.Name)
                         and node.func.id in functions)
        is_bare_connect = (isinstance(node, ast.Call)
                           and isinstance(node.func, ast.Name)
                           and node.func.id == "connect"
                           and node.func.id not in functions)
        is_any_connect = (isinstance(node, ast.Call)
                          and isinstance(node.func, ast.Name)
                          and node.func.id == "connect")
        if not (is_attr_connect or is_alias_call or is_any_connect):
            continue

        driver, detail = _classify_call(node, modules, functions)
        call_text = ast.unparse(node)[:80]

        if driver is None:
            records.append({"file": rel, "line": node.lineno, "call": call_text,
                            "timeout": None, "status": "unresolved", "driver": "?",
                            "why": detail})
            continue

        if driver != "psycopg":
            records.append({"file": rel, "line": node.lineno, "call": call_text,
                            "timeout": None, "status": "non_postgres", "driver": driver,
                            "why": detail})
            continue

        ok, why, value = _timeout_verdict(node)
        records.append({"file": rel, "line": node.lineno, "call": call_text,
                        "timeout": value, "status": "bounded" if ok else "unbounded",
                        "driver": "psycopg", "why": why})
    return records


def _import_text(node) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # noqa: BLE001
        return ""


def _scan_root(root: Path) -> list[dict]:
    out: list[dict] = []
    for p in sorted(root.rglob("*.py")):
        if p.name.startswith("_probe") or "_tmp_probe" in p.name:
            continue
        out.extend(_scan_file(p))
    return out


def inventory() -> list[dict]:
    out: list[dict] = []
    for root in SCAN_ROOTS:
        out.extend(_scan_root(root))
    return out


def _registered(record: dict) -> bool:
    return any(record["file"] == e["file"] and record.get("driver") == e["driver"]
               for e in EXCEPTIONS)


class TestConnectionInventory:
    """Fail closed: only a verified `connect_timeout=5` on a psycopg call counts as covered."""

    def test_every_psycopg_call_is_bounded(self):
        bad = [r for r in inventory() if r["status"] == "unbounded"]
        assert not bad, "\n".join(
            f"{r['file']}:{r['line']} — {r['why']} — {r['call']}" for r in bad)

    def test_unresolved_calls_fail_closed(self):
        bad = [r for r in inventory() if r["status"] == "unresolved"]
        assert not bad, "\n".join(
            f"{r['file']}:{r['line']} — {r['why']} — {r['call']}" for r in bad)

    def test_unsupported_psycopg_imports_fail_closed(self):
        """A wildcard import binds an unknown name set, so nothing in that file is trustworthy."""
        bad = [r for r in inventory() if r["status"] == "unresolved_import"]
        assert not bad, "\n".join(
            f"{r['file']}:{r['line']} — {r['why']}" for r in bad)

    def test_non_postgres_calls_must_be_registered(self):
        seen = [r for r in inventory() if r["status"] == "non_postgres"]
        unregistered = [r for r in seen if not _registered(r)]
        assert not unregistered, "\n".join(
            f"{r['file']}:{r['line']} — driver {r['driver']!r} is not in EXCEPTIONS"
            for r in unregistered)

    def test_every_registered_exception_actually_exists(self):
        seen = {(r["file"], r.get("driver")) for r in inventory()}
        stale = [e for e in EXCEPTIONS if (e["file"], e["driver"]) not in seen]
        assert not stale, f"registered exceptions with no matching call: {stale}"

    def test_exceptions_state_a_reason(self):
        for e in EXCEPTIONS:
            assert e.get("reason"), f"{e['file']} is registered without a reason"

    def test_inventory_covers_both_roots(self):
        files = {r["file"] for r in inventory() if r["status"] == "bounded"}
        assert any(f.startswith("scripts") for f in files), "no script sites found"
        assert any(f.startswith("services") for f in files), "no test-suite sites found"

    def test_bounded_count_is_measured_not_assumed(self):
        bounded = [r for r in inventory() if r["status"] == "bounded"]
        assert bounded, "no bounded psycopg connections were found at all"
        for r in bounded:
            assert r["timeout"] == TIMEOUT_VALUE


class TestWildcardImportFailsClosed:
    """`from psycopg import *` must fail whether or not a call is visible."""

    def _scan(self, tmp_path, body: str) -> list[dict]:
        f = tmp_path / "probe_wild.py"
        f.write_text(body, encoding="utf-8")
        return _scan_file(f)

    def test_wildcard_with_bare_connect_is_rejected(self, tmp_path):
        r = self._scan(tmp_path, "from psycopg import *\nconnect(url)\n")
        statuses = {x["status"] for x in r}
        assert "unresolved_import" in statuses, r
        assert any(x["status"] in ("unresolved", "unbounded") for x in r), (
            "the bare connect() must also be recorded as unresolvable")

    def test_wildcard_with_explicit_timeout_is_still_rejected(self, tmp_path):
        """An explicit timeout does not make the binding resolvable."""
        r = self._scan(tmp_path, "from psycopg import *\nconnect(url, connect_timeout=5)\n")
        assert any(x["status"] == "unresolved_import" for x in r), (
            "a wildcard import must fail even when the visible call carries a timeout")

    def test_wildcard_with_no_call_at_all_is_rejected(self, tmp_path):
        """Absence of a visible call is not evidence that no call exists."""
        r = self._scan(tmp_path, "from psycopg import *\nx = 1\n")
        assert any(x["status"] == "unresolved_import" for x in r), r

    def test_wildcard_status_is_not_an_exception(self, tmp_path):
        r = self._scan(tmp_path, "from psycopg import *\nconnect(url)\n")
        assert all(x["status"] != "exception" for x in r), (
            "a wildcard import must never be silently exempted")
        assert not any(_registered(x) for x in r)

    def test_bare_connect_without_import_is_unresolved(self, tmp_path):
        r = self._scan(tmp_path, "connect(url)\n")
        assert r and r[0]["status"] == "unresolved", r


class TestPsycopgAliasDetection:
    """Every documented alias form must be resolved to psycopg, not exempted."""

    def _scan(self, tmp_path, body: str) -> list[dict]:
        f = tmp_path / "probe_alias.py"
        f.write_text(body, encoding="utf-8")
        return _scan_file(f)

    def test_plain_import(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg\npsycopg.connect(url, connect_timeout=5)\n")
        assert len(r) == 1 and r[0]["status"] == "bounded"

    def test_import_as_alias(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg as pg\npg.connect(url, connect_timeout=5)\n")
        assert len(r) == 1, r
        assert r[0]["status"] == "bounded", r[0]

    def test_from_import_connect(self, tmp_path):
        r = self._scan(tmp_path, "from psycopg import connect\nconnect(url, connect_timeout=5)\n")
        assert len(r) == 1, r
        assert r[0]["status"] == "bounded", r[0]

    def test_from_import_connect_as_alias(self, tmp_path):
        r = self._scan(tmp_path,
                       "from psycopg import connect as pg_connect\n"
                       "pg_connect(url, connect_timeout=5)\n")
        assert len(r) == 1, r
        assert r[0]["status"] == "bounded", r[0]

    def test_assignment_alias(self, tmp_path):
        r = self._scan(tmp_path,
                       "import psycopg\nc = psycopg.connect\nc(url, connect_timeout=5)\n")
        assert any(x["status"] == "bounded" for x in r), r

    def test_alias_without_timeout_fails(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg as pg\npg.connect(url)\n")
        assert r[0]["status"] == "unbounded", r[0]

    def test_aliased_sqlite_is_non_postgres_not_exempt(self, tmp_path):
        r = self._scan(tmp_path, "import sqlite3 as sq\nsq.connect(db)\n")
        assert r[0]["status"] == "non_postgres"
        assert r[0]["driver"] == "sq"
        assert not _registered(r[0]), "an unregistered alias must not pass"


class TestTimeoutVerdicts:

    def _scan(self, tmp_path, body: str) -> list[dict]:
        f = tmp_path / "probe_to.py"
        f.write_text(body, encoding="utf-8")
        return _scan_file(f)

    def test_wrong_value_fails(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg\npsycopg.connect(url, connect_timeout=99)\n")
        assert r[0]["status"] == "unbounded"

    def test_dynamic_value_is_not_a_pass(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg\nT=5\npsycopg.connect(url, connect_timeout=T)\n")
        assert r[0]["status"] == "unbounded"
        assert "literal" in r[0]["why"]

    def test_kwargs_splat_is_not_a_pass(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg\nkw={}\npsycopg.connect(url, **kw)\n")
        assert r[0]["status"] == "unbounded"
        assert "kwargs" in r[0]["why"]

    def test_duplicate_keyword_fails(self, tmp_path):
        r = self._scan(tmp_path,
                       "import psycopg\npsycopg.connect(url, connect_timeout=5, connect_timeout=5)\n")
        assert r[0]["status"] == "unbounded"
        assert "duplicate" in r[0]["why"]

    def test_bool_true_is_not_accepted_as_five(self, tmp_path):
        r = self._scan(tmp_path, "import psycopg\npsycopg.connect(url, connect_timeout=True)\n")
        assert r[0]["status"] == "unbounded", r[0]
        assert "bool" in r[0]["why"]

    def test_one_bounded_one_unbounded_in_the_same_file_fails(self, tmp_path):
        r = self._scan(tmp_path,
                       "import psycopg\n"
                       "a = psycopg.connect(url, connect_timeout=5)\n"
                       "b = psycopg.connect(url)\n")
        statuses = sorted(x["status"] for x in r)
        assert statuses == ["bounded", "unbounded"], statuses

    def test_a_timeout_string_elsewhere_cannot_satisfy(self, tmp_path):
        r = self._scan(tmp_path,
                       "import psycopg\n"
                       "# connect_timeout=5 in a comment means nothing\n"
                       "MESSAGE = 'connect_timeout=5'\n"
                       "a = psycopg.connect(url)\n")
        assert r[-1]["status"] == "unbounded"


class TestCallerUrlIsPreserved:

    def test_no_script_assigns_the_database_url(self):
        offenders = []
        for p in sorted(SCAN_ROOTS[0].rglob("*.py")):
            if 'os.environ["NPN_DATABASE_URL"] =' in p.read_text(encoding="utf-8"):
                offenders.append(_relposix(p))
        assert not offenders, f"these scripts overwrite a caller-supplied URL: {offenders}"
