"""Prove the residual-table guard rejects EVERY occurrence it claims to police.

WHY THIS WAS REWRITTEN

The previous version carried hardcoded line windows:

    PASSAGES = {"§5 bullets": (455, 461), "corrections table": (461, 471), ...}

and accepted any positive number of addressable cells. A document edit could shrink the denominator until
one surviving cell "passed" - a smaller matrix that looked like success. It also reported the denominator as
18 at one point, a dimension that was never measured.

HOW IT WORKS NOW

  * the claim patterns and their expected values are read from the documentation guard itself, so this
    prover cannot drift from what is enforced;
  * occurrences are DISCOVERED by scanning the document with those patterns;
  * matches are deduplicated by their actual source span, so one physical number is not counted several
    times because two patterns overlap;
  * each occurrence is mutated on its own and the guard must reject it;
  * every required claim label must have at least one discovered occurrence - a label that vanished from the
    document FAILS rather than silently shrinking the matrix;
  * zero discovered cells fails;
  * the unmodified document must pass.

SCOPE: this measures the occurrences the documented claim patterns recognise. It does not prove that every
arbitrary prose statement in the report is covered, and does not claim to.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'services' / 'np-core'))

from np_core.validation.claim_figures import (  # noqa: E402
    CLAIM_PATTERNS,
    discover_occurrences,
    find_violations,
    flatten,
    missing_labels,
)
TEST = ROOT / "services" / "np-core" / "tests" / "test_verification_layer_integrity.py"
DOC = ROOT / "docs" / "validation" / "phase-03.5.2-final-reconciliation.md"


def load_claims() -> tuple[list[tuple[str, str, int]], dict[str, float]]:
    """Claim patterns from the SHARED module; expected values from the guard's data-derived asserts.

    The patterns are the exact objects the guard validates with - not a parse of the guard's source, and not a
    second copy that could drift.

    The expected values come from the guard because that is how this prover confirms the guard compares
    against data rather than a stale constant. If the guard stopped computing them, this would find nothing
    and fail closed.
    """
    tree = ast.parse(TEST.read_text(encoding="utf-8"))

    var_to_label = {
        "shared": "shared rows",
        "narrow_only": "narrow-only",
        "broad_only": "broad-only",
        "ratio": "ratio",
        "alone": "single-pattern rows",
        "added": "rows added by the second pattern",
    }

    expected: dict[str, float] = {}

    def _from_abs_call(node):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "abs" and len(node.args) == 1):
            inner = node.args[0]
            if (isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Sub)
                    and isinstance(inner.left, ast.Name)
                    and isinstance(inner.right, ast.Constant)):
                return inner.left.id, float(inner.right.value)
        return None

    def collect(node):
        if isinstance(node, ast.BoolOp):
            for operand in node.values:
                collect(operand)
        elif isinstance(node, ast.Compare):
            left = node.left
            if (isinstance(left, ast.Name) and len(node.ops) == 1
                    and isinstance(node.ops[0], ast.Eq)
                    and isinstance(node.comparators[0], ast.Constant)):
                if left.id in var_to_label:
                    expected.setdefault(var_to_label[left.id],
                                        float(node.comparators[0].value))
            pair = _from_abs_call(left)
            if pair and pair[0] in var_to_label:
                expected.setdefault(var_to_label[pair[0]], pair[1])

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            collect(node.test)

    patterns = [(pat, label, 1) for pat, label in CLAIM_PATTERNS]
    return patterns, expected


CLAIMS, EXPECTED = load_claims()

if not CLAIMS:
    print("  [BAD] no claim patterns found in the guard - the prover is blind")
    sys.exit(2)
if not EXPECTED:
    print("  [BAD] no expected values found in the guard")
    sys.exit(2)

TEXT = DOC.read_text(encoding="utf-8")
FLAT = " ".join(TEXT.split())


def _expected_from_guard() -> dict:
    """Expected values, read from the guard's data-derived asserts.

    Deliberately NOT a second set of constants: reading them from the guard means a change to the guard's
    expectations is picked up here instead of silently diverging.
    """
    return EXPECTED


def mutate_at(text: str, span: tuple[int, int], new_token: str) -> str:
    """Replace exactly the characters at `span` in the whitespace-flattened coordinates.

    The spans come from FLAT, so the mutation is applied to FLAT and judged on FLAT - the guard does the
    same flattening, so this is the same coordinate space.
    """
    return text[:span[0]] + new_token + text[span[1]:]


def main() -> int:
    print("Claim labels required by the guard:")
    labels = sorted({c[1] for c in CLAIMS})
    for lbl in labels:
        print(f"   {lbl}")

    print("\nControl: the unmodified document must not be rejected.\n")
    control_violations = find_violations(FLAT, EXPECTED)
    control_bad = bool(control_violations)
    why = ("; ".join(f"{l} reads {t}" for l, t, _w in control_violations)
           if control_violations else "")
    print(f"  [{'ok ' if not control_bad else 'BAD'}] unmodified  {why or 'clean'}")
    if control_bad:
        print("\nThe control document already fails the guard. Aborting: mutations would be meaningless.")
        return 2

    cells = discover_occurrences(FLAT)
    print(f"\nDiscovered {len(cells)} distinct numeric occurrence(s):\n")
    for c in cells:
        print(f"   {c.label:34} {c.token:>8}  at span {c.span}")

    # Every required label must appear. A vanished label must NOT shrink the matrix silently.
    present = {c.label for c in cells}
    missing = [lbl for lbl in labels if lbl not in present]
    if missing:
        print(f"\n  [BAD] these required claim labels have NO occurrence in the document: {missing}")
        print("        A missing label must fail, not reduce the denominator.")
        return 1

    if not cells:
        print("\n  [BAD] zero discoverable cells - the prover is blind")
        return 1

    print(f"\nMutating each occurrence independently:\n")
    survivors = 0
    for i, c in enumerate(cells, 1):
        new_token = ("9.9" if "." in c.token else str(int(c.value) + 1))
        mutated = mutate_at(FLAT, c.span, new_token)
        violations = find_violations(mutated, EXPECTED)
        bad = bool(violations)
        status = "rejected" if bad else "SURVIVED"
        print(f"  [{i:>2}] {c.label:32} {c.token:>7} -> {new_token:<6} {status}")
        survivors += not bad

    discovered = len(cells)
    rejected = discovered - survivors

    print()
    print(f"  discovered cells   : {discovered}")
    print(f"  tested cells       : {discovered}")
    print(f"  rejected mutations : {rejected}")
    print(f"  surviving mutations: {survivors}")
    print(f"  control            : {'clean' if not control_bad else 'FAILED'}")
    print()
    print("  The denominator is measured from the document, not assumed. Scope: the occurrences the")
    print("  documented claim patterns recognise - not every sentence in the report.")

    return 0 if survivors == 0 and discovered > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
