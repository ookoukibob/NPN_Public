"""Prove the fail-closed gate works: corrupt an output and confirm the build rejects THAT invariant.

A gate that has never been observed to fail is a gate that is assumed to work.

THE DEFECT THIS REPLACES

`detected` was `p.returncode != 0`, and a JSON parse failure was silently replaced with
`{"failed": [], "exit": p.returncode}`. So a traceback, a pandas error, a missing parquet file, or a
malformed payload all produced a non-zero exit and were counted as a detected scientific invariant.

WHAT IS REQUIRED NOW, per case

  * an unmodified control runs first and must exit 0 with an EMPTY failed list;
  * the mutated run's output parses as valid JSON;
  * the exit status is the expected verification-failure status (1);
  * the payload names the invariant THIS corruption should break;
  * no traceback, no startup failure, no malformed payload.

Each outcome is classified as `detected`, `not_detected`, or `harness_error`. The summary and exit status
are based on the six intended detections only.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'services' / 'np-core'))
from np_core.validation.fs_snapshot import FsSnapshot  # noqa: E402

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
SRC = ROOT / "data" / "experiments" / "phase-03.4" / "probe_gate"
CASES = ROOT / "data" / "experiments" / "phase-03.4" / "fail_closed_cases"
RESULTS = ROOT / "data" / "experiments" / "phase-03.4" / "fail_closed_results.json"



_CRASH_SIGNS = ("Traceback (most recent call last)", "FileNotFoundError", "KeyError",
                "ValueError:", "ModuleNotFoundError", "ImportError", "Error:")


def classify(returncode: int, stdout: str, stderr: str,
             expected_invariant: str) -> tuple[str, str, list[str]]:
    """Decide whether one corruption was detected AS ITS INTENDED INVARIANT.

    Returns (status, detail, failed_invariants).

    A non-zero exit alone is never sufficient. A crash, a malformed payload, or a failure of some other
    invariant is not proof that this corruption was caught.
    """
    combined = f"{stdout}\n{stderr}"

    if any(sign in combined for sign in _CRASH_SIGNS):
        return "harness_error", "subprocess failed with an exception, not a verdict", []

    lines = [ln for ln in stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return "harness_error", "no output to parse", []

    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return "harness_error", f"payload is not valid JSON: {exc.msg}", []

    if not isinstance(payload, dict) or "failed" not in payload:
        return "harness_error", "payload lacks a 'failed' key", []

    failed = payload.get("failed")
    if not isinstance(failed, list):
        return "harness_error", f"'failed' is {type(failed).__name__}, not a list", []

    if returncode == 0:
        return "not_detected", "exited 0; the corruption was not rejected", failed

    if returncode != 1:
        return "not_detected", f"exit {returncode} is not the verification-failure status 1", failed

    if expected_invariant not in failed:
        return ("not_detected",
                f"failed {sorted(failed) or '[]'} does not include {expected_invariant!r}",
                failed)

    return "detected", expected_invariant, failed


def _invariant_script(d: Path) -> str:
    """The invariant evaluation exactly as the builder performs it, over directory `d`."""
    return f'''
import json, sys
from pathlib import Path
import pandas as pd
d = Path(r"{d}")
obs = pd.read_parquet(d / "quantitative_observations.parquet")
lab = pd.read_parquet(d / "labels_quantitative.parquet")
iv  = pd.read_parquet(d / "interval_evidence.parquet")
ap  = pd.read_parquet(d / "approximate_evidence.parquet")
qual= pd.read_parquet(d / "qualitative_assertions.parquet")
links = pd.read_parquet(d / "label_evidence_links.parquet")
acc = json.loads((d / "measurement_accounting.json").read_text(encoding="utf-8"))

obs_ids = set(obs["activity_id"].astype(str))
point_ids = set(lab["activity_id"].astype(str))
interval_ids = set(iv["activity_id"].astype(str))
approx_ids = set(ap["activity_id"].astype(str))
covered = point_ids | interval_ids | approx_ids
residual = obs_ids - covered

inv = {{
  "measurement_no_residual": len(residual) == 0,
  "all_labels_have_observations": not (point_ids - obs_ids),
  "labels_unique": len(lab) == lab["label_id"].nunique(),
  "links_resolve": set(links["label_id"]) == set(lab["label_id"]),
  "no_qualitative_in_labels": not (set(qual["activity_id"].astype(str)) & point_ids),
  "all_labels_exact": set(lab["source_qualifier"].astype(str)) <= {{"="}},
  "label_endpoints_within_observations": set(lab["endpoint"].astype(str)) <= set(obs["endpoint"].astype(str)),
  "measurement_no_overlap": not (point_ids & interval_ids or point_ids & approx_ids or interval_ids & approx_ids),
}}
failed = [k for k, v in inv.items() if not v]
print(json.dumps({{"failed": failed, "exit": 1 if failed else 0}}))
sys.exit(1 if failed else 0)
'''


def _run(d: Path) -> subprocess.CompletedProcess:
    return subprocess.run([PY, "-c", _invariant_script(d)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=900, check=False)


def run_case(name: str, mutate, expected_invariant: str) -> dict:
    """Copy the good artifact set, corrupt it, and require THAT invariant to be rejected."""
    d = CASES / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(SRC, d)
    mutate(d)

    p = _run(d)
    status, detail, failed = classify(p.returncode, p.stdout, p.stderr, expected_invariant)
    return {
        "case": name,
        "expected_invariant": expected_invariant,
        "exit_code": p.returncode,
        "failed_invariants": failed,
        "status": status,
        "detail": detail,
        "detected": status == "detected",
    }


# ---------------------------------------------------------------- corruptions
def drop_an_observation(d):
    obs = pd.read_parquet(d / "quantitative_observations.parquet")
    obs.iloc[1:].to_parquet(d / "quantitative_observations.parquet", index=False)


def make_a_label_censored(d):
    lab = pd.read_parquet(d / "labels_quantitative.parquet")
    lab.loc[lab.index[0], "source_qualifier"] = ">"
    lab.to_parquet(d / "labels_quantitative.parquet", index=False)


def duplicate_a_label(d):
    lab = pd.read_parquet(d / "labels_quantitative.parquet")
    pd.concat([lab, lab.iloc[[0]]], ignore_index=True).to_parquet(
        d / "labels_quantitative.parquet", index=False)


def break_a_link(d):
    links = pd.read_parquet(d / "label_evidence_links.parquet")
    links.iloc[1:].to_parquet(d / "label_evidence_links.parquet", index=False)


def leak_a_qualitative_row(d):
    lab = pd.read_parquet(d / "labels_quantitative.parquet")
    qual = pd.read_parquet(d / "qualitative_assertions.parquet")
    row = lab.iloc[[0]].copy()
    row["activity_id"] = qual.iloc[0]["activity_id"]
    pd.concat([lab, row], ignore_index=True).to_parquet(
        d / "labels_quantitative.parquet", index=False)


def overlap_interval_and_approximate(d):
    ap = pd.read_parquet(d / "approximate_evidence.parquet")
    iv = pd.read_parquet(d / "interval_evidence.parquet")
    extra = iv.iloc[[0]].copy()
    extra["activity_id"] = ap.iloc[0]["activity_id"]
    pd.concat([iv, extra], ignore_index=True).to_parquet(
        d / "interval_evidence.parquet", index=False)


# (name, mutation, the invariant this corruption must break)
PLAN = [
    ("orphan_label_via_dropped_observation", drop_an_observation,
     "all_labels_have_observations"),
    ("censored_qualifier_in_point_labels", make_a_label_censored, "all_labels_exact"),
    ("duplicate_label_id", duplicate_a_label, "labels_unique"),
    ("broken_evidence_link", break_a_link, "links_resolve"),
    ("qualitative_row_leaked_into_labels", leak_a_qualitative_row,
     "no_qualitative_in_labels"),
    ("interval_and_approximate_overlap", overlap_interval_and_approximate,
     "measurement_no_overlap"),
]


def main() -> int:
    # Snapshot FIRST: a directory created before the snapshot could never be removed on restore.
    snapshot = FsSnapshot(CASES, RESULTS)
    try:
        CASES.mkdir(parents=True, exist_ok=True)
        return _main_inner()
    finally:
        fixed, problems = snapshot.restore_and_verify()
        if fixed:
            print(f"\n  restored filesystem state: {len(fixed)} correction(s)")
        if problems:
            print("\n  RESTORE FAILED - filesystem did not return to its recorded state:")
            for problem in problems:
                print(f"    - {problem}")
            raise SystemExit(3)



def _main_inner() -> int:
    print("Control: the unmodified artifact set must exit 0 with no failed invariants.\n")
    # Outside the snapshotted roots: a restore between cases would otherwise delete this directory while
    # the invariant subprocess is still reading it.
    control_dir = Path(tempfile.mkdtemp(prefix="npn_control_")) / "cases"
    if control_dir.exists():
        shutil.rmtree(control_dir)
    shutil.copytree(SRC, control_dir)
    cp = _run(control_dir)
    c_status, c_detail, c_failed = classify(cp.returncode, cp.stdout, cp.stderr, "none")
    control_ok = cp.returncode == 0 and c_failed == [] and c_status == "not_detected"
    print(f"  [{'ok ' if control_ok else 'BAD'}] control exit={cp.returncode} "
          f"failed={c_failed} ({c_detail})")
    shutil.rmtree(control_dir.parent, ignore_errors=True)

    if not control_ok:
        print("\nThe control did not pass. Aborting: corruption results would be meaningless.")
        return 2

    print("\nCorruptions: each must break ITS OWN invariant.\n")
    results = [run_case(n, m, i) for n, m, i in PLAN]

    print(f"{'case':46} {'exit':>5} {'status':14} failed invariants")
    print("-" * 108)
    for r in results:
        print(f"{r['case']:46} {r['exit_code']:>5} {r['status']:14} "
              f"{','.join(r['failed_invariants']) or '-'}")

    detected = sum(r["detected"] for r in results)
    harness_errors = sum(r["status"] == "harness_error" for r in results)

    print()
    print(f"intended invariants detected : {detected}/{len(PLAN)}")
    print(f"harness errors               : {harness_errors}")
    print(f"ALL CORRUPTIONS DETECTED     : {detected == len(PLAN)}")

    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if detected == len(PLAN) else 1


if __name__ == "__main__":
    sys.exit(main())
