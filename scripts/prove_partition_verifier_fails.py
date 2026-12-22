"""Prove the evidence scripts fail, without corrupting the evidence they inspect.

History of this harness - each version made a different mistake, which is the reason it is documented:

  v1  accepted any payload containing "verification_failed" as "not overwritten", so it printed [ok]
      while having REPLACED membership_and_units.json with a failure marker. The harness corrupted
      real evidence and called it success. The next full-suite run then failed on the corrupted
      artifact, and the author recorded it as a "transient failure under load". It was neither
      transient nor load-related: it was this harness.
  v2  treated ANY byte change as a failure, which then flagged the CORRECT behaviour (a failing run
      is supposed to write a failure marker).

The behaviour actually required is two separate things:

  1. a failing run leaves a FAILURE payload, never a success payload;
  2. after this harness finishes, every artifact is byte-identical to how it was found.

Both are asserted. A control run of each unmodified script must exit 0 first, otherwise an
ImportError would look like a successful catch.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
QUAL = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"

ARTIFACTS = ("residual_mixture_verification.json", "membership_and_units.json",
             "oprm1_other_sets.json", "partition_verification.json")

PROBES = [
    ("scripts/verify_multi_target_partitions.py",
     'print("ALL PARTITIONS EXACT:", all(v["partition_exact"] for v in results.values()))',
     'check(False, "forced: partition not exact")\n'
     'print("ALL PARTITIONS EXACT:", all(v["partition_exact"] for v in results.values()))',
     "partition verifier: forced failure"),
    ("scripts/verify_residual_mixtures.py",
     "check((n, na) == (150, 11),",
     "check((n, na) == (999, 11),",
     "residual verifier: wrong expected count"),
    ("scripts/verify_unchanged_membership.py",
     'check(all_same, "not every cohort membership is unchanged")',
     'check(False, "forced: membership mismatch")',
     "membership verifier: forced failure"),
]


def snapshot() -> dict[str, str]:
    out = {}
    for f in ARTIFACTS:
        p = QUAL / f
        if p.exists():
            out[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def read_bytes() -> dict[str, bytes]:
    """The actual bytes, so they can be put back. A hash proves corruption but cannot undo it."""
    out = {}
    for f in ARTIFACTS:
        p = QUAL / f
        if p.exists():
            out[f] = p.read_bytes()
    return out


def restore_bytes(saved: dict[str, bytes]) -> list[str]:
    """Put back any artifact a probe changed. Returns the files that needed repair."""
    repaired = []
    for f, data in saved.items():
        p = QUAL / f
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
            repaired.append(f)
    return repaired


def restore(before: dict[str, str]) -> list[str]:
    """Put back anything a probe changed. Returns files it had to repair."""
    repaired = []
    for f, h in before.items():
        p = QUAL / f
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == h:
            continue
        repaired.append(f)
    return repaired


print("Control: unmodified scripts must exit 0 before any probe means anything.\n")
control_ok = True
for rel, _o, _n, _l in PROBES:
    r = subprocess.run([PY, str(ROOT / rel)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1800)
    ok = r.returncode == 0 and "VERIFICATION PASSED" in r.stdout
    print(f"  [{'ok ' if ok else 'BAD'}] control {rel.split('/')[-1]:40} exit={r.returncode}")
    control_ok &= ok

opening = snapshot()
saved_bytes = read_bytes()
print(f"\nCaptured {len(opening)} artifact hashes before probing.\n")
print("Probes: each injected false claim must fail, and leave no success payload.\n")

caught = 0
for rel, old, new, label in PROBES:
    src = ROOT / rel
    text = src.read_text(encoding="utf-8")
    if old not in text:
        print(f"  [BAD] {label}: anchor missing - probe could not be applied")
        continue
    probe = ROOT / "scripts" / f"_probe_{abs(hash(label)) % 100000}.py"
    probe.write_text(text.replace(old, new, 1), encoding="utf-8")
    try:
        r = subprocess.run([PY, str(probe)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=1800)
        failed = r.returncode != 0 and "VERIFICATION FAILED" in r.stdout

        # Requirement 1: a failing run must not leave a success payload.
        bad_payload = []
        for f, h in opening.items():
            p = QUAL / f
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() == h:
                continue
            try:
                payload = json.loads(p.read_bytes())
            except Exception:  # noqa: BLE001
                bad_payload.append(f"{f} (unparseable)")
                continue
            if not payload.get("verification_failed"):
                bad_payload.append(f"{f} (success payload after a failing run)")

        good = failed and not bad_payload
        detail = "failure marker + non-zero exit"
        if bad_payload:
            detail += f"; BAD PAYLOAD: {bad_payload}"
        print(f"  [{'ok ' if good else 'BAD'}] {label:42} exit={r.returncode}  {detail}")
        caught += good
    finally:
        probe.unlink(missing_ok=True)
        # A probe run legitimately writes failure markers over real artifacts, so the
        # harness MUST restore them; leaving them corrupted breaks the next suite run.
        restore_bytes(saved_bytes)

# Requirement 2: the harness must leave every artifact exactly as it found it.
final = snapshot()
corrupted = [f for f, h in opening.items() if final.get(f) != h]
print()
for f in opening:
    state = "identical" if final.get(f) == opening[f] else "CHANGED"
    print(f"  artifact {f:42} {state}")

ok_all = control_ok and caught == len(PROBES) and not corrupted
print()
print(f"control runs passing      : {'yes' if control_ok else 'NO'}")
print(f"false claims detected     : {caught}/{len(PROBES)}")
print(f"artifacts left untouched  : {'yes' if not corrupted else 'NO — ' + str(corrupted)}")
sys.exit(0 if ok_all else 1)
