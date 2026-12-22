"""Stage 6: make the registry validator fail closed and state its scope precisely.

WHAT THE OLD VALIDATOR DID NOT DO, and why that mattered:

  * If a query's `bao_label IN (...)` was rewritten as `= ANY (ARRAY[...])`, the regex found no
    IN-list, returned None, and the comparison `None != registry_list` DID fail - good. But if the
    registry had also been left empty, both sides were None and the check passed while the SQL
    restricted nothing. A restriction could silently become invisible.
  * Same class of hazard for `assay_type <> 'A'` written as `NOT (assay_type = 'A')`, or
    `assay_type NOT IN ('A','T')`, or a CTE that applies the restriction elsewhere.
  * `context_classifier: description` was never checked against anything.

FIX: every validated field now requires that the SQL contains a RECOGNISED pattern. An unrecognised
form is an ERROR ("unsupported syntax - verify manually"), never a silent pass. The registry must
declare a restriction and the SQL must contain a parseable expression of it; absence on either side
is a failure.

This is explicitly a PATTERN CHECKER over a known set of query shapes. It does not parse SQL. It
cannot prove two predicates are semantically equivalent - only that the markers it knows about are
present and consistent. Callers must not describe it as more than that.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
SQL_ROOT = ROOT / "services" / "np-core" / "sql"


class RegistryError(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    status: str          # 'ok' | 'fail' | 'unsupported'
    detail: str = ""


@dataclass
class CandidateReport:
    candidate_id: str
    checks: list[Check] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(c.status in ("fail", "unsupported") for c in self.checks)


def _read_query(name: str) -> str:
    p = SQL_ROOT / "queries" / f"{name}.sql"
    if not p.exists():
        raise RegistryError(f"registered query does not exist: {p}")
    return p.read_text(encoding="utf-8")


def _strip_comments(sql: str) -> str:
    """Remove `--` comments so prose cannot be mistaken for a predicate."""
    return "\n".join(re.sub(r"--.*$", "", ln) for ln in sql.splitlines())


# --- recognised SQL shapes ------------------------------------------------------------
# Each helper returns (status, value). status 'unsupported' means the SQL contains something the
# checker cannot interpret with confidence - which must FAIL rather than pass.

_BAO_IN = re.compile(r"sa\.bao_label\s+IN\s*\(([^)]*)\)", re.S | re.I)
_BAO_ANY = re.compile(r"sa\.bao_label\s*=\s*ANY\s*\(", re.S | re.I)
_BAO_EQ = re.compile(r"sa\.bao_label\s*=\s*'", re.I)

_AT_NEQ = re.compile(r"assay_type\s*<>\s*'([A-Z]+)'", re.I)
_AT_NOTIN = re.compile(r"assay_type\s+NOT\s+IN\s*\(([^)]*)\)", re.S | re.I)
_AT_EQ = re.compile(r"assay_type\s*=\s*'([A-Z]+)'", re.I)
_AT_NEG_PAREN = re.compile(r"NOT\s*\(\s*(?:\w+\.)?assay_type\s*=\s*'([A-Z]+)'", re.I)

_CTX_CASE = re.compile(r"CASE(.*?)END\s+AS\s+assay_context", re.S | re.I)
_CTX_THEN = re.compile(r"THEN\s+'([a-z_]+)'", re.I)
_CTX_ELSE = re.compile(r"ELSE\s+'([a-z_]+)'", re.I)


def check_bao(sql: str, declared: list[str] | None) -> Check:
    m = _BAO_IN.search(sql)
    if m:
        found = re.findall(r"'([^']+)'", m.group(1))
        if declared is None:
            return Check("assay_format_allowed", "fail",
                         f"SQL restricts bao_label to {found} but registry declares none")
        if set(found) != set(declared):
            return Check("assay_format_allowed", "fail",
                         f"registry {sorted(declared)} != SQL {sorted(set(found))}")
        return Check("assay_format_allowed", "ok", f"{len(found)} formats")
    if _BAO_ANY.search(sql) or _BAO_EQ.search(sql):
        return Check("assay_format_allowed", "unsupported",
                     "bao_label is restricted in a form this checker cannot read "
                     "(= ANY / equality). Verify manually or rewrite as IN (...).")
    if declared:
        return Check("assay_format_allowed", "fail",
                     f"registry declares {sorted(declared)} but SQL has no recognised bao_label "
                     f"restriction")
    return Check("assay_format_allowed", "ok", "no format restriction declared or applied")


def check_assay_excluded(sql: str, declared: list[str] | None) -> Check:
    found: list[str] = []
    for m in _AT_NEQ.finditer(sql):
        found.append(m.group(1))
    for m in _AT_NOTIN.finditer(sql):
        found.extend(re.findall(r"'([A-Z]+)'", m.group(1)))
    for m in _AT_NEG_PAREN.finditer(sql):
        found.append(m.group(1))
    if found:
        if declared is None:
            return Check("assay_type_excluded", "fail",
                         f"SQL excludes {sorted(set(found))} but registry declares none")
        if set(found) != set(declared):
            return Check("assay_type_excluded", "fail",
                         f"registry {sorted(declared)} != SQL {sorted(set(found))}")
        return Check("assay_type_excluded", "ok", str(sorted(set(found))))
    if declared:
        return Check("assay_type_excluded", "fail",
                     f"registry excludes {sorted(declared)} but SQL has no recognised exclusion")
    return Check("assay_type_excluded", "ok", "none")


def check_assay_required(sql: str, declared: list[str] | None) -> Check:
    """An equality is a REQUIREMENT only when it is not negated.

    `NOT (assay_type = 'A')` is an exclusion written in a different shape. Reading it as a
    requirement produced a false failure on a correct query - caught by the fail-closed proof.
    """
    negated = {m.group(1) for m in _AT_NEG_PAREN.finditer(sql)}
    eq = [m.group(1) for m in _AT_EQ.finditer(sql)]
    eq = [v for v in eq if v not in negated and not re.search(rf"<>\s*'{v}'", sql)]
    if eq:
        if declared is None or set(eq) != set(declared):
            return Check("assay_type_required", "fail",
                         f"SQL requires {sorted(set(eq))} but registry declares {declared}")
        return Check("assay_type_required", "ok", str(sorted(set(eq))))
    if declared:
        return Check("assay_type_required", "fail",
                     f"registry claims a requirement {sorted(declared)} the SQL does not impose")
    return Check("assay_type_required", "ok", "no requirement on either side")


def check_strata(sql: str, declared: dict | None, classifier: str | None) -> Check:
    m = _CTX_CASE.search(sql)
    if m:
        body = m.group(1)
        labels = _CTX_THEN.findall(body)
        labels += _CTX_ELSE.findall(body)
        seen, uniq = set(), []
        for x in labels:
            if x not in seen:
                seen.add(x)
                uniq.append(x)
        if declared is None:
            return Check("context_strata", "fail",
                         f"SQL emits strata {uniq} but registry declares none")
        if set(uniq) != set(declared):
            return Check("context_strata", "fail",
                         f"registry {sorted(declared)} != SQL {sorted(seen)}")
        # context_classifier: every stratum assignment must be driven by the assay DESCRIPTION.
        #
        # Checking for the word "description" anywhere in the CASE is too weak: the OPRM1 CASE has
        # one WHEN with three OR-ed pattern clauses, so replacing one clause left the other two and
        # the check still passed on a query partly driven by bao_label. The rule is therefore: any
        # ILIKE inside the CASE must reference sa.description, and the CASE must contain at least one.
        ilike_targets = re.findall(r"(\w+(?:\.\w+)?)\s+ILIKE", body, re.I)
        if not ilike_targets:
            return Check("context_classifier", "unsupported",
                         "the CASE assigns strata without any ILIKE predicate this checker can read")
        non_description = sorted({t for t in ilike_targets
                                  if not t.lower().endswith("description")})
        reads_description = not non_description
        if non_description:
            return Check("context_classifier", "fail",
                         f"the stratum CASE reads {non_description} instead of the assay "
                         f"description; the registry claims a description classifier")
        if reads_description and classifier != "description":
            return Check("context_classifier", "fail",
                         "registry declares a description classifier the SQL does not implement")
        return Check("context_classifier", "ok",
                     "description-derived" if reads_description else "not description-derived")
    if declared:
        return Check("context_strata", "fail",
                     f"registry declares strata {sorted(declared)} but the SQL has no "
                     f"recognised CASE ... END AS assay_context")
    if classifier:
        return Check("context_classifier", "fail",
                     f"registry declares classifier {classifier!r} but the SQL has no stratifier")
    return Check("context_classifier", "ok", "no stratification")


def check_default(declared_default, strata_check: Check, strata: dict | None) -> Check:
    if declared_default is None:
        return Check("default_assay_context", "ok", "none")
    if strata is None:
        return Check("default_assay_context", "fail",
                     f"default {declared_default!r} set but the query has no stratifier")
    if strata_check.status != "ok":
        return Check("default_assay_context", "unsupported",
                     "cannot validate: the stratum list is not mechanically confirmed")
    if declared_default not in strata:
        return Check("default_assay_context", "fail",
                     f"default {declared_default!r} is not an emitted stratum {sorted(strata)}")
    return Check("default_assay_context", "ok", declared_default)


def check_target(sql: str, tid: str) -> Check:
    if f"'{tid}'" not in sql:
        return Check("target_id", "fail", f"query does not reference {tid}")
    return Check("target_id", "ok", tid)


def check_candidate(c: dict) -> CandidateReport:
    cid = c["candidate_id"]
    rep = CandidateReport(cid)
    name = c.get("canonical_query")
    if not name:
        rep.checks.append(Check("canonical_query", "fail", "not registered"))
        return rep

    raw = _read_query(name)
    sql = _strip_comments(raw)

    rep.checks.append(check_target(sql, c["target_id"]))
    rep.checks.append(check_bao(sql, c.get("assay_format_allowed")))
    rep.checks.append(check_assay_excluded(sql, c.get("assay_type_excluded")))
    rep.checks.append(check_assay_required(sql, c.get("assay_type_required")))
    strata = c.get("context_strata")
    sc = check_strata(sql, list(strata) if strata else None, c.get("context_classifier"))
    rep.checks.append(sc)
    rep.checks.append(check_default(c.get("default_assay_context"), sc,
                                    list(strata) if strata else None))

    excl = c.get("exclusion_query")
    if excl:
        esql = _strip_comments(_read_query(excl))
        rep.checks.append(Check("exclusion_target", "ok" if f"'{c['target_id']}'" in esql
                                else "fail",
                                "exclusion query references the same target"))
    return rep


def main() -> int:
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    print(f"registry {reg.get('registry_version')}  snapshot {reg.get('snapshot_id')}")
    print("scope: pattern check over known canonical-SQL shapes - NOT a SQL parser")
    print()

    failures = 0
    for c in reg["candidates"]:
        if not c.get("canonical_query"):
            continue
        rep = check_candidate(c)
        worst = "FAIL" if rep.failed else "ok"
        print(f"  {rep.candidate_id:14} {worst}")
        for chk in rep.checks:
            if chk.status != "ok":
                print(f"      {chk.status.upper():12} {chk.name}: {chk.detail}")
                failures += 1

    print()
    if failures:
        print(f"REGISTRY/SQL INCONSISTENT: {failures} problem(s)")
        return 1
    print("REGISTRY MATCHES SQL (within the documented checker scope)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
