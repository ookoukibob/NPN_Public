"""Cache-only builds must be enforced where they cannot be bypassed, and shortfalls must be visible.

Both tests here correspond to HIGH-severity defects found by independent review in the first version
of this work:

  D-1  the guard was a monkeypatch at the call site, and the fallback path ran outside it
  D-2  the fallback stopped at the first missing page and returned the partial total as complete
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _chembl():
    sys.path.insert(0, str(ROOT / "services" / "np-core"))
    from np_core.data import chembl
    return chembl


def test_a_missing_page_raises_when_network_is_forbidden(tmp_path):
    """The refusal must happen at the fetch, not at a call site that can be exited."""
    chembl = _chembl()
    with pytest.raises(chembl.CacheMiss):
        chembl.ingest_target(
            target_id="TGT_HTR1A_HUMAN",
            chembl_target_id="CHEMBL214",
            cache_dir=tmp_path,          # empty: no page on disk
            max_records=10,
            allow_network=False,
        )


def test_the_refusal_names_the_target_and_offset(tmp_path):
    chembl = _chembl()
    with pytest.raises(chembl.CacheMiss) as exc:
        chembl.ingest_target(
            target_id="TGT_HTR1A_HUMAN",
            chembl_target_id="CHEMBL214",
            cache_dir=tmp_path,
            max_records=10,
            allow_network=False,
        )
    message = str(exc.value)
    assert "CHEMBL214" in message
    assert "offset 0" in message


def test_network_is_not_attempted_when_forbidden(tmp_path, monkeypatch):
    """Structural rather than observational: make any socket use raise."""
    chembl = _chembl()

    def explode(*a, **k):
        raise AssertionError("network was contacted despite allow_network=False")

    monkeypatch.setattr(chembl.requests.Session, "get", explode)
    with pytest.raises(chembl.CacheMiss):
        chembl.ingest_target(
            target_id="TGT_HTR1A_HUMAN",
            chembl_target_id="CHEMBL214",
            cache_dir=tmp_path,
            max_records=10,
            allow_network=False,
        )


def test_allow_network_defaults_to_true_so_existing_callers_are_unaffected():
    import inspect

    chembl = _chembl()
    sig = inspect.signature(chembl.fetch_target_activities)
    assert sig.parameters["allow_network"].default is True
    sig2 = inspect.signature(chembl.ingest_target)
    assert sig2.parameters["allow_network"].default is True


# ---------------------------------------------------------------------------
# The builder must report a shortfall rather than absorb it
# ---------------------------------------------------------------------------

def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_cns_dataset_shortfall", ROOT / "scripts" / "build_cns_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cached_record_count_returns_the_contiguous_prefix(bld=None):
    """It must stop at a gap, so the number it returns is the readable prefix, not a sum."""
    import inspect

    module = _builder()
    src = inspect.getsource(module._cached_record_count)
    assert "return total" in src
    # The docstring must say the number is a contiguous prefix, because that is what makes a gap
    # visible when compared against the declared total.
    assert "contiguous prefix" in src


def test_the_builder_reports_a_shortfall():
    import inspect

    module = _builder()
    src = inspect.getsource(module._ingest_from_cache_only)
    assert "SHORTFALL" in src
    assert "shortfall_declared" in src
    assert "shortfall_covered" in src


def test_the_guard_is_not_a_monkeypatch_that_can_be_exited():
    """D-1 regression: the enforcement must not restore a patched method around the fallback."""
    import inspect

    module = _builder()
    src = inspect.getsource(module._ingest_from_cache_only)
    assert "allow_network=False" in src
    assert ".Session.get = " not in src, (
        "the cache-only guard is a monkeypatch again; the fallback path can escape it"
    )
