"""Prove N3/N4 are now live: break each script's own claim and require a non-zero exit.

Before this fix, `resolve_oprm1_units.py` and `summarize_drd2_benchmark.py` had a verdict block with
ZERO `check()` call sites, so `VIOLATIONS` was always empty and the exit was unreachable. Their output
said "VERIFICATION PASSED" while proving nothing.

A control run must exit 0 first, so an ImportError cannot masquerade as a successful catch.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

# Child processes must not inherit a console code page: our scripts print non-ASCII (e.g. '⊆'),
# and a GBK console makes them raise UnicodeEncodeError, which this harness would misread as a
# failing verification.
CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


PROBES = [
    ("scripts/resolve_oprm1_units.py",
     'check(ledger == without_floor,',
     'check(False,',
     "resolve_oprm1_units: ledger equality forced false"),
    ("scripts/resolve_oprm1_units.py",
     'check(len(with_floor) == 636,',
     'check(len(with_floor) == 999,',
     "resolve_oprm1_units: wrong expected 636"),
    ("scripts/summarize_drd2_benchmark.py",
     'check(s["partition"]["union_equals_universe"],',
     'check(False,',
     "summarize_drd2: partition forced false"),
    ("scripts/summarize_drd2_benchmark.py",
     'check(s["partition"]["one_row_per_activity"],',
     'check(False,',
     "summarize_drd2: one-row-per-activity forced false"),
]

print("Control: unmodified scripts must exit 0.\n")
control_ok = True
for rel in {p[0] for p in PROBES}:
    r = subprocess.run([PY, str(ROOT / rel)], capture_output=True, text=True, env=CHILD_ENV,
                       encoding="utf-8", errors="replace", timeout=1800, cwd=str(ROOT))
    ok = r.returncode == 0 and "VERIFICATION PASSED" in r.stdout
    print(f"  [{'ok ' if ok else 'BAD'}] control {rel.split('/')[-1]:40} exit={r.returncode}")
    control_ok &= ok

print("\nProbes: each broken claim must produce a failure marker and non-zero exit.\n")
caught = 0
for rel, old, new, label in PROBES:
    src = ROOT / rel
    text = src.read_text(encoding="utf-8")
    if old not in text:
        print(f"  [BAD] {label}: anchor missing - probe could not be applied")
        continue
    probe = ROOT / "scripts" / f"_np_{abs(hash(label)) % 100000}.py"
    probe.write_text(text.replace(old, new, 1), encoding="utf-8")
    try:
        r = subprocess.run([PY, str(probe)], capture_output=True, text=True, env=CHILD_ENV,
                           encoding="utf-8", errors="replace", timeout=1800, cwd=str(ROOT))
        failed = r.returncode != 0 and "VERIFICATION FAILED" in r.stdout
        print(f"  [{'ok ' if failed else 'BAD'}] {label:46} exit={r.returncode}")
        caught += failed
    finally:
        probe.unlink(missing_ok=True)

print()
print(f"control runs passing: {'yes' if control_ok else 'NO'}")
print(f"{caught}/{len(PROBES)} broken claims detected")
sys.exit(0 if caught == len(PROBES) and control_ok else 1)
