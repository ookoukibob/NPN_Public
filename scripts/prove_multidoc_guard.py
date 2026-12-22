"""Prove the guard now covers BOTH current documents, including the reconciliation report.

The reviewer's decisive test: restore the withdrawn `0.71%` into the reconciliation report and the suite
stayed green, because the guard's regex matched zero rows of its seven-column table.

Each mutation below is applied to a document whose numbers the guard must police, and the guard's own
logic is required to reject it.
"""
import importlib.util as ilu
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

spec = ilu.spec_from_file_location(
    "g", ROOT / "services" / "np-core" / "tests" / "test_numeric_documentation_guards.py")
m = ilu.module_from_spec(spec)
sys.modules["g"] = m
spec.loader.exec_module(m)

T = m.TestResidualTableMatchesRegistry()

DOCS = {
    "qualification": ROOT / "docs" / "validation"
    / "phase-03.5-multitarget-qualification.md",
    "reconciliation": ROOT / "docs" / "validation"
    / "phase-03.5.2-final-reconciliation.md",
}

print("Coverage: how many residual rows does the parser find in each document?\n")
for name, path in DOCS.items():
    rows = list(T._residual_rows(path.read_text(encoding="utf-8")))
    print(f"  {name:16} {len(rows)} rows")
    for r in rows:
        print(f"     {r[0]:12} {r[1][:44]:46} {r[2]:>4} {r[3]:>3} {r[4]:>10} {r[5]}")

MUTATIONS = [
    ("qualification", "restore 0.71%", "0.78%", "0.71%"),
    ("qualification", "ACHE rows 60->55", "| 60 | 6 |", "| 55 | 6 |"),
    ("qualification", "OPRM1 admitted 24->25", "GTP\u03b3S rows admitted | 24 |",
     "GTP\u03b3S rows admitted | 25 |"),
    ("reconciliation", "restore 0.71%", "0.78%", "0.71%"),
    ("reconciliation", "KCNH2 rows 150->149", "**150**", "**149**"),
    ("reconciliation", "OPRM1 excluded 24.33->20.00", "24.33%", "20.00%"),
    ("reconciliation", "witness replaced", "`1982158`", "`0000000`"),
    ("reconciliation", "OPRM1 admitted row deleted",
     "| oprm1_ki | **GTP\u03b3S functional** rows admitted | **24** | **5** | "
     "6,127 displacement | 0.39% | `1982158` |", ""),
]


def guard_fails_on(path: Path, text: str) -> tuple[bool, str]:
    """Run the guard's value test against a document at a temp location."""
    tmp = Path(tempfile.mkdtemp()) / path.name
    tmp.write_text(text, encoding="utf-8")
    orig_docs = (ROOT / "docs" / "validation")
    # Point discovery at a directory holding only this document.
    shim = Path(tempfile.mkdtemp()) / "validation"
    shim.mkdir()
    # Copy both documents under test, with only the target replaced by the mutated text. Discovery is
    # overridden below to exactly these two - the harness tests the value comparison, and the suite
    # tests discovery. Copying the whole directory pulled in unrelated notes files that legitimately
    # yield no residual rows and tripped the parser-blindness assertion.
    for other in DOCS.values():
        shutil.copy(other, shim / other.name)
    shutil.copy(tmp, shim / path.name)
    orig_root = m.ROOT
    try:
        m.ROOT = shim.parent
        m.TestResidualTableMatchesRegistry._documents = lambda self: sorted(
            (m.ROOT / "validation").glob("*.md"), key=lambda q: q.name)
        T.test_every_residual_row_in_every_document()
        return False, "passed"
    except AssertionError as exc:
        return True, str(exc).splitlines()[0][:92]
    finally:
        m.ROOT = orig_root
        try:
            del m.TestResidualTableMatchesRegistry._documents
        except AttributeError:
            pass
        shutil.rmtree(shim.parent, ignore_errors=True)


print("\nControl: each unmodified document must pass.\n")
control_ok = True
for name, path in DOCS.items():
    failed, why = guard_fails_on(path, path.read_text(encoding="utf-8"))
    ok = not failed
    print(f"  [{'ok ' if ok else 'BAD'}] control {name:16} {why}")
    control_ok &= ok

print("\nMutations: each must be rejected.\n")
caught = 0
for name, label, old, new in MUTATIONS:
    path = DOCS[name]
    text = path.read_text(encoding="utf-8")
    if old not in text:
        print(f"  [BAD] {name}/{label:34} anchor not found")
        continue
    failed, why = guard_fails_on(path, text.replace(old, new, 1))
    print(f"  [{'ok ' if failed else 'BAD'}] {name}/{label:34} {why}")
    caught += failed

print()
print(f"control docs passing : {'yes' if control_ok else 'NO'}")
print(f"{caught}/{len(MUTATIONS)} mutations rejected")
sys.exit(0 if caught == len(MUTATIONS) and control_ok else 1)
