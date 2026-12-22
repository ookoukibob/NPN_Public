"""Prove the split-table guard catches the defect it was written for.

The reviewer showed the previous guard passed when the v1 numbers were restored in scaffold_disjoint
or document_holdout, because it only parsed rows where the cohort cell was non-blank.

This substitutes a mutated document into the parser and asserts the guard's own logic rejects it.
"""
import importlib.util as ilu
import re
import sys
from pathlib import Path

# Derived from this file's location so the script runs from any checkout.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

_spec = ilu.spec_from_file_location(
    "guards", ROOT / "services" / "np-core" / "tests"
    / "test_numeric_documentation_guards.py")
g = ilu.module_from_spec(_spec)
sys.modules["guards"] = g
_spec.loader.exec_module(g)

DOC = (ROOT / "docs" / "validation" / "phase-03.5-multitarget-qualification.md").read_text(
    encoding="utf-8")

print("baseline parse:")
rows = g._split_rows(DOC)
print(f"  rows parsed: {len(rows)}")
for cid, split, total in rows:
    flag = "  <-- SUPERSEDED" if g.SUPERSEDED.get(cid) == total else ""
    print(f"    {cid:14} {split:20} {total:>7,}{flag}")

CASES = [
    ("v1 numbers restored in scaffold_disjoint (KCNH2)",
     re.sub(r"(\| kcnh2_ic50 \| compound_identity \| [^\n]*\n\| \| scaffold_disjoint \| )"
            r"5,632 / 1,258 / 1,377", r"\g<1>8,393 / 1,818 / 1,742", DOC)),
    ("v1 numbers restored in document_holdout (KCNH2)",
     re.sub(r"(\| \| document_holdout \| )5,806 / 1,111 / 1,350",
            r"\g<1>8,384 / 1,696 / 1,873", DOC)),
    ("v1 numbers restored in scaffold_disjoint (OPRM1)",
     re.sub(r"(\| oprm1_ki \| compound_identity \| [^\n]*\n\| \| scaffold_disjoint \| )"
            r"4,288 / 996 / 843", r"\g<1>4,810 / 949 / 914", DOC)),
    ("OPRM1 rows deleted",
     re.sub(r"\| oprm1_ki \| compound_identity \|[^\n]*\n(\|[^\n]*\n){2}", "", DOC)),
]

print()
bad = 0
for name, mutated in CASES:
    if mutated == DOC:
        print(f"  [BAD] {name}: mutation did not apply")
        bad += 1
        continue
    m_rows = g._split_rows(mutated)
    problems = []
    if len(m_rows) != 9:
        problems.append(f"parsed {len(m_rows)} rows, not 9")
    for cid, split, total in m_rows:
        if g.SUPERSEDED.get(cid) == total:
            problems.append(f"{cid}/{split} sums to superseded {total:,}")
        if total != g.CURRENT[cid]:
            problems.append(f"{cid}/{split} sums to {total:,} != current {g.CURRENT[cid]:,}")
    caught = bool(problems)
    if not caught:
        bad += 1
    print(f"  [{'ok ' if caught else 'BAD'}] {name}")
    if caught:
        print(f"        guard would fail: {problems[0]}")

print()
print(f"{len(CASES) - bad}/{len(CASES)} mutations detected")
sys.exit(0 if bad == 0 else 1)
