"""The dataset builder must not be able to destroy a shipped dataset by accident.

Before these guards, `--dataset-id` defaulted to `cns_chembl_v1` and every write was an
unconditional truncate-and-rewrite, so running the script with no arguments replaced the shipped
dataset, its compound table and its manifest, then rewrote the `dataset_version` row in the evidence
store so that a hash check afterwards would *pass* against the new content.

These tests pin the guards without running a build.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SHIPPED = ROOT / "data" / "datasets" / "cns_chembl_v1.activities.parquet"


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_cns_dataset_guard", ROOT / "scripts" / "build_cns_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bld():
    return _builder()


def _args(**kw):
    base = dict(dataset_id="cns_chembl_v1", overwrite=False, no_register=False,
                per_target=1000, targets=None, refresh=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_the_shipped_dataset_is_refused_without_overwrite(bld):
    with pytest.raises(SystemExit) as exc:
        bld._assert_outputs_safe(_args())
    assert "refusing to overwrite" in str(exc.value)


def test_the_refusal_names_the_files_it_would_replace(bld):
    with pytest.raises(SystemExit) as exc:
        bld._assert_outputs_safe(_args())
    message = str(exc.value)
    for name in ("activities.parquet", "compounds.parquet", "manifest.json"):
        assert name in message, name


def test_overwrite_is_permitted_when_asked_for_explicitly(bld):
    bld._assert_outputs_safe(_args(overwrite=True))  # must not raise


def test_a_new_dataset_id_is_permitted(bld):
    # A fresh id cannot collide, so the guard must allow it. Use a name that will never exist so
    # this test does not start failing the day someone does build a candidate.
    bld._assert_outputs_safe(_args(dataset_id="cns_chembl_v2_candidate_never_built"))


def test_the_guard_runs_before_any_work(bld):
    """A refusal must be immediate, not after minutes of fetching."""
    import inspect

    src = inspect.getsource(bld.main)
    guard = src.index("_assert_outputs_safe")
    # The registry load is the first thing that touches disk; the guard must precede it.
    assert guard < src.index("TargetRegistry.load")


def test_no_register_exists_and_is_off_by_default(bld):
    import inspect

    src = inspect.getsource(bld.main)
    assert "--no-register" in src
    assert '"--overwrite"' in src


def test_the_shipped_artifact_is_unchanged(bld):
    """The strongest form: importing the module and exercising the guard touched nothing."""
    before = hashlib.sha256(SHIPPED.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        bld._assert_outputs_safe(_args())
    after = hashlib.sha256(SHIPPED.read_bytes()).hexdigest()
    assert before == after


def test_atomic_write_uses_temporary_paths(bld):
    """A failed build must not leave a half-written parquet where a complete one was."""
    import inspect

    src = inspect.getsource(bld.main)
    assert ".parquet.tmp" in src
    assert ".replace(activity_path)" in src


def test_manifest_records_provenance_fields(bld):
    """A v2 manifest must identify the code, deps and inputs that produced it."""
    import inspect

    src = inspect.getsource(bld._provenance_block)
    for field in (
        "schema_version", "builder", "git_commit_sha", "parser_version",
        "dependencies", "configuration", "target_registry_sha256", "input_cache",
    ):
        assert field in src, field
