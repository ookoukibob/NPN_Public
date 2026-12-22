"""Stage 6.4: prove the validator fails closed on syntax it does not understand.

The hazard this guards against: a restriction re-expressed in a form the checker's regex does not
match could silently read as "no restriction found", and a pass would be reported for a query that
still restricts - or for a registry that declares a restriction the SQL no longer has.

Each case mutates a copy of a query and asserts the validator reports a FAILURE, never a pass.
"""
from __future__ import annotations

import importlib.util as ilu
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
SQL_ROOT = ROOT / "services" / "np-core" / "sql"

# A dataclass needs its module registered in sys.modules before it can be created; loading a file
# by path alone leaves __module__ unset and dataclass() raises AttributeError.
_spec = ilu.spec_from_file_location("vr", ROOT / "scripts" / "validate_registry.py")
vr = ilu.module_from_spec(_spec)
sys.modules["vr"] = vr
_spec.loader.exec_module(vr)


def with_temp_query(qname: str, transform) -> Path:
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(SQL_ROOT / "queries", tmp / "queries")
    target = tmp / "queries" / f"{qname}.sql"
    target.write_text(transform(target.read_text(encoding="utf-8")), encoding="utf-8")
    return tmp


def run_against(tmp_root: Path) -> list[str]:
    old = vr.SQL_ROOT
    vr.SQL_ROOT = tmp_root
    try:
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        msgs = []
        for c in reg["candidates"]:
            if not c.get("canonical_query"):
                continue
            rep = vr.check_candidate(c)
            for chk in rep.checks:
                if chk.status in ("fail", "unsupported"):
                    msgs.append(f"{rep.candidate_id}/{chk.name}/{chk.status}: {chk.detail}")
        return msgs
    finally:
        vr.SQL_ROOT = old


KCNH2_BAO = ("sa.bao_label IN ('single protein format', 'cell-based format', 'cell membrane format',\n"
             "                       'assay format', 'organism-based format', 'tissue-based format')")

CASES = [
    ("bao_label re-expressed as = ANY", "benchmarks/kcnh2_ic50/eligible_v3",
     lambda s: s.replace(KCNH2_BAO, "sa.bao_label = ANY (ARRAY['single protein format'])"),
     "unsupported"),
    ("bao_label restriction deleted", "benchmarks/kcnh2_ic50/eligible_v3",
     lambda s: s.replace("AND " + KCNH2_BAO, ""),
     "no recognised bao_label restriction"),
    ("ADME as NOT (assay_type = 'A') — recognised", "benchmarks/oprm1_ki/eligible_v2",
     lambda s: s.replace("l.assay_type <> 'A'", "NOT (l.assay_type = 'A')"),
     "ok"),
    ("ADME as NOT IN — recognised", "benchmarks/oprm1_ki/eligible_v2",
     lambda s: s.replace("l.assay_type <> 'A'", "l.assay_type NOT IN ('A')"),
     "ok"),
    ("ADME exclusion deleted", "benchmarks/oprm1_ki/eligible_v2",
     lambda s: s.replace("AND l.assay_type <> 'A'", ""),
     "no recognised exclusion"),
    ("OPRM1 B-only rule reintroduced", "benchmarks/oprm1_ki/eligible_v2",
     lambda s: s.replace("AND l.assay_type <> 'A'",
                         "AND l.assay_type <> 'A'\n  AND l.assay_type = 'B'"),
     "requires"),
    ("stratum renamed", "benchmarks/kcnh2_ic50/eligible_v3",
     lambda s: s.replace("THEN 'functional_block'", "THEN 'functional'"),
     "context_strata"),
    ("classifier no longer reads description", "benchmarks/oprm1_ki/eligible_v2",
     lambda s: s.replace("sa.description ILIKE %(pat_displacement_1)s",
                         "sa.bao_label ILIKE %(pat_displacement_1)s"),
     "context_classifier"),
    ("target changed", "benchmarks/ache_ic50/eligible_v1",
     lambda s: s.replace("'TGT_ACHE_HUMAN'", "'TGT_BCHE_HUMAN'"),
     "does not reference"),
]

print("Proving the validator fails closed. A case that expects 'ok' must produce NO failure.\n")
bad = 0
for name, qname, transform, expect in CASES:
    tmp = with_temp_query(qname, transform)
    msgs = run_against(tmp)
    if expect == "ok":
        ok = not msgs
        verdict = "pass (no false positive)" if ok else f"FALSE POSITIVE: {msgs}"
    else:
        ok = any(expect in m for m in msgs)
        verdict = (f"detected: {msgs[0][:76]}" if ok else f"NOT DETECTED — msgs={msgs}")
    if not ok:
        bad += 1
    print(f"  [{'ok ' if ok else 'BAD'}] {name:38} {verdict}")
    shutil.rmtree(tmp, ignore_errors=True)

print()
print(f"{len(CASES) - bad}/{len(CASES)} cases behaved correctly")
sys.exit(0 if bad == 0 else 1)
