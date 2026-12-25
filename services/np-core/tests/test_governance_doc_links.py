"""Doc-link integrity: governance and candidate-artifact references must resolve.

This test protects the reader-facing contract. Every relative markdown link in
README.md and docs/, every `docs/...md` reference in the candidate manifests /
public verifier / candidate builder, and the governance document names used by
candidate code must resolve to an actual file in this checkout. No broken link
is allowed to look like an existing document.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
DOC_REF_RE = re.compile(r"docs/[A-Za-z0-9_./-]+\.md")
CANDIDATE_MANIFESTS = sorted((ROOT / "data" / "candidates").glob("*/*.manifest.json"))


def _local_target(link: str) -> str | None:
    link = link.strip()
    if link.startswith("http://") or link.startswith("https://") or link.startswith("#"):
        return None
    if link.startswith("mailto:"):
        return None
    return link.split("#", 1)[0]


def test_readme_markdown_links_resolve():
    readme = ROOT / "README.md"
    assert readme.exists()
    broken = []
    for m in LINK_RE.finditer(readme.read_text(encoding="utf-8")):
        target = _local_target(m.group(1))
        if target is None:
            continue
        path = (readme.parent / target).resolve()
        if not path.exists():
            broken.append((m.group(1), str(path)))
    assert broken == [], f"README contains broken local links: {broken}"


def test_governance_doc_links_resolve():
    docs = ROOT / "docs"
    assert docs.is_dir(), "public docs/ tree is missing"
    broken = []
    markdown_files = list(docs.rglob("*.md"))
    assert markdown_files, "no governance documents found"
    for md in markdown_files:
        text = md.read_text(encoding="utf-8")
        for m in LINK_RE.finditer(text):
            target = _local_target(m.group(1))
            if target is None:
                continue
            path = (md.parent / target).resolve()
            if not path.exists():
                broken.append((str(md.relative_to(ROOT)), m.group(1)))
    assert broken == [], f"governance documents contain broken links: {broken}"


def test_candidate_manifest_and_code_governance_refs_resolve():
    """Historical manifests stay byte-immutable; the doc they name must exist."""
    assert CANDIDATE_MANIFESTS, "no candidate manifests found"
    broken = []
    for manifest in CANDIDATE_MANIFESTS:
        text = manifest.read_text(encoding="utf-8")
        for ref in DOC_REF_RE.findall(text):
            if not (ROOT / ref).exists():
                broken.append((str(manifest.relative_to(ROOT)), ref))
    code_files = [
        ROOT / "scripts" / "build_candidate_dataset.py",
        ROOT / "scripts" / "verify_candidate_artifact.py",
        ROOT / "services" / "np-core" / "np_core" / "bench" / "candidate_reconstruction.py",
        ROOT / "services" / "np-core" / "np_core" / "bench" / "training_qualification.py",
        ROOT / "services" / "np-core" / "np_core" / "models" / "validity_gate.py",
    ]
    for code in code_files:
        assert code.exists(), code
        for ref in DOC_REF_RE.findall(code.read_text(encoding="utf-8")):
            if not (ROOT / ref).exists():
                broken.append((str(code.relative_to(ROOT)), ref))
    assert broken == [], f"broken governance references: {broken}"


def test_governance_doc_contains_required_topic_headings():
    doc = ROOT / "docs" / "governance" / "DATA_SEMANTICS_AND_QUALIFICATION.md"
    assert doc.exists(), "the public governance document is missing"
    text = doc.read_text(encoding="utf-8")
    required = [
        "Layers that must never be conflated",
        "ChEMBL measurement versus annotation",
        "Field preservation and raw/normalized separation",
        "Assay technique semantics",
        "Endpoint acquisition versus conversion capability",
        "Canonical target identity namespace",
        "Quarantine is classification, not discard",
        "Qualification boundaries",
        "Version axes and change rules",
        "Artifact verification contract",
        "Unresolved scientific questions",
        "Change control and review requirements",
    ]
    for heading in required:
        assert heading in text, f"governance document omits topic: {heading}"
    for boundary in ("NOT_EXPERT_REVIEWED", "INSUFFICIENT_VALIDATION_DATA",
                     "RULE_BASED_PROVISIONAL", "NOT_QUALIFIED"):
        assert boundary in text, f"governance document omits qualification boundary: {boundary}"
    assert "no implied independent expert review" in text.lower() or (
        "no human expert adjudication" in text.lower()
    )
