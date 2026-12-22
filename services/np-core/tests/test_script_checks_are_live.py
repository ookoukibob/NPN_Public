"""Every `s["partition"]["..."]` reference must be a key the script actually constructs.

`X == d.get(k, X)` is always true, so a check against a key that does not exist passes regardless of
the data - verification-shaped code that verifies nothing. This derives both sets from the source and
fails on any referenced-but-not-constructed key.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"


def _partition_keys(text: str) -> tuple[set[str], set[str]]:
    """(keys referenced, keys constructed) for the dict literal `s["partition"] = {...}`."""
    used = set(re.findall(r's\["partition"\]\["([a-z_]+)"\]', text))
    m = re.search(r's\["partition"\] = \{(.*?)\n\}', text, re.S)
    built = set(re.findall(r'"([a-z_]+)":', m.group(1))) if m else set()
    return used, built


CASES = [(p.name, p.read_text(encoding="utf-8")) for p in SCRIPTS.glob("*.py")]
WITH_PARTITION = [(n, t) for n, t in CASES if 's["partition"] = {' in t]


def test_there_is_at_least_one_script_using_a_partition_dict():
    """An empty param list would make every case below vacuous."""
    assert WITH_PARTITION, "no script builds an s['partition'] dict - the guard would prove nothing"


@pytest.mark.parametrize("name,text", WITH_PARTITION, ids=[n for n, _t in WITH_PARTITION])
def test_no_reference_to_a_key_that_is_never_constructed(name, text):
    used, built = _partition_keys(text)
    missing = sorted(used - built)
    assert not missing, (
        f"{name} references partition keys it never constructs: {missing}. A check against such a "
        f"key passes regardless of the data (or raises), and is not a check.")


@pytest.mark.parametrize("name,text", WITH_PARTITION, ids=[n for n, _t in WITH_PARTITION])
def test_every_check_has_a_real_condition(name, text):
    """A check whose argument is a literal True/False-invariance cannot fail."""
    bad = re.findall(r"check\(([^,\n]*)\)", text)
    tautological = [b for b in bad if re.fullmatch(r"True|1|not False", b.strip())]
    assert not tautological, f"{name} has tautological checks: {tautological}"
