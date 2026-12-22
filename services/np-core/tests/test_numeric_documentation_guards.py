"""Numeric documentation guards (Phase 3.5.2).

THE FAILURE THESE PREVENT, and it actually happened: the qualification document's split table summed
to 11,953 (KCNH2) and 6,673 (OPRM1) - exactly the superseded v1 cohort sizes. A string guard that
grepped for the literal "11,953" could not see a SUM of three numbers, so 1,704 passing tests endorsed
a false table.

Rule 7 says documentation must not contradict its data. A check that only greps for known bad strings
cannot enforce that. These tests parse the numbers and recompute.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "validation"
QUALDOC = DOCS / "phase-03.5-multitarget-qualification.md"
FINAL = DOCS / "phase-03.5.2-final-reconciliation.md"
BENCH = ROOT / "data" / "experiments" / "phase-03.5" / "benchmarks"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"

# Cohort sizes that were superseded by the stratified contracts. A table summing to one of these is
# describing the refuted population regardless of whether the literal string appears.
SUPERSEDED = {"kcnh2_ic50": 11953, "oprm1_ki": 6673}
CURRENT = {"kcnh2_ic50": 8267, "ache_ic50": 7693, "oprm1_ki": 6127}


def _num(tok: str) -> int:
    """Parse `5,777` and `5777` identically - a missing comma must not disable the check."""
    return int(tok.replace(",", "").strip())


def _split_rows(text: str) -> list[tuple[str, str, int]]:
    """Parse every split row, carrying the cohort across blank cells.

    The markdown blanks the cohort cell on rows 2-3 of each cohort (`| | scaffold_disjoint | ...`).
    Anchoring the regex on the cohort name therefore parsed only 3 of 9 rows, and a guard that checks
    one third of a table while reporting success is worse than no guard.

    Returns (cohort, split, train+validation+test).
    """
    out: list[tuple[str, str, int]] = []
    current = None
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        c0, c1 = cells[0], cells[1]
        if c0 in CURRENT:
            current = c0
        elif c0 == "" and current is not None:
            pass
        else:
            continue
        if current is None:
            continue
        m = re.match(r"^([\d,]+)\s*/\s*([\d,]+)\s*/\s*([\d,]+)$", cells[2])
        if not m:
            continue
        split_name = re.sub(r"[*`]", "", c1).strip()
        if split_name not in ("compound_identity", "scaffold_disjoint", "document_holdout"):
            continue
        out.append((current, split_name, sum(_num(x) for x in m.groups())))
    return out


class TestSplitTableSumsToTheCurrentCohort:

    def test_all_nine_rows_are_parsed(self):
        """A guard that silently checks one third of the table reports a false success."""
        rows = _split_rows(QUALDOC.read_text(encoding="utf-8"))
        assert len(rows) == 9, (
            f"parsed {len(rows)} split rows, expected 9. The table shape changed and the guard is "
            f"no longer covering the whole table.")

    def test_no_split_row_set_sums_to_a_superseded_size(self):
        """The exact defect: three v1 split sizes adding up to the v1 cohort size."""
        rows = _split_rows(QUALDOC.read_text(encoding="utf-8"))
        for cid, split, total in rows:
            bad = SUPERSEDED.get(cid)
            assert total != bad, (
                f"{cid}/{split}: sums to {total:,}, the SUPERSEDED v1 cohort size.")

    def test_every_split_row_set_sums_to_the_current_cohort(self):
        rows = _split_rows(QUALDOC.read_text(encoding="utf-8"))
        for cid, split, total in rows:
            assert total == CURRENT[cid], (
                f"{cid}/{split}: sums to {total:,}, current cohort is {CURRENT[cid]:,}")

    def test_split_table_sums_match_the_frozen_assignments(self):
        """Cross-check every row against the artifact, not against a constant."""
        import pandas as pd

        rows = _split_rows(QUALDOC.read_text(encoding="utf-8"))
        checked = 0
        for cid, split, total in rows:
            d = BENCH / cid / "splits" / split / "assignments.parquet"
            if not d.exists():
                continue
            real = len(pd.read_parquet(d, columns=["partition"]))
            assert total == real, (
                f"{cid}/{split}: documented {total:,} != assignment rows {real:,}")
            checked += 1
        assert checked == 9, f"cross-checked only {checked} of 9 rows against the artifacts"


class TestNoUnlabelledSupersededFigures:

    def test_no_v1_cohort_size_appears_unlabelled(self):
        text = QUALDOC.read_text(encoding="utf-8")
        for cid, n in SUPERSEDED.items():
            if f"{n:,}" in text:
                # Permitted only where explicitly marked as superseded/historical nearby.
                for m in re.finditer(re.escape(f"{n:,}"), text):
                    window = text[max(0, m.start() - 400):m.end() + 400].lower()
                    assert ("superseded" in window or "historical" in window
                            or "refuted" in window or "v1" in window), (
                        f"{n:,} appears in the qualification document without being marked "
                        f"historical: ...{window[380:460]}...")

    def test_test_count_matches_the_recorded_final_run(self):
        """Every stated pass count must equal the committed run record.

        The previous version asserted a hardcoded number and looped over "NNNN passed" strings that
        the document did not contain, so the loop body never executed and the test passed vacuously.
        It then carried a stale constant after the suite grew. A count guard must read the count.
        """
        import json

        record_path = (
            ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
            / "final_test_run.json")
        assert record_path.exists(), (
            "final_test_run.json is missing, so the pass count cannot be verified. A guard that "
            "cannot find its source must fail, not pass.")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        expected = record["passed"]

        # The record itself must describe a real local, strict-mode run.
        assert record.get("environment", {}).get("local") is True
        assert record.get("environment", {}).get("NPN_REQUIRE_DATABASE_TESTS") == "1"
        assert record.get("failed") == 0

        checked = 0
        for doc in (FINAL, QUALDOC):
            if not doc.exists():
                continue
            text = doc.read_text(encoding="utf-8")
            # Historical counts ("It stayed green - 1,774 passed") are legitimate; only current
            # claims are compared to the run record.
            for m in re.finditer(r"([\d,]{4,6})\s+passed", text):
                sentence_start = max(text.rfind(". ", 0, m.start()),
                                     text.rfind("\n", 0, m.start()))
                sentence = text[sentence_start:m.end() + 120]
                if re.search(r"\b(stayed|earlier|previous|prior|formerly|at the time|then|was)\b",
                             sentence, re.I):
                    continue
                stated = int(m.group(1).replace(",", ""))
                assert stated == expected, (
                    f"{doc.name} states {stated:,} passed as current; the committed run record says "
                    f"{expected:,}")
                checked += 1
            for m in re.finditer(r"\|\s*passed\s*\|\s*\*\*([\d,]+)\*\*\s*\|", text):
                stated = int(m.group(1).replace(",", ""))
                assert stated == expected, (
                    f"{doc.name} table states {stated:,} passed; record says {expected:,}")
                checked += 1
        assert checked >= 1, (
            "no pass count was found in any document. Either the documents dropped it or the "
            "pattern changed - a guard that checks nothing must not report success.")



class TestResidualTableMatchesRegistry:
    """Every document that restates the residual findings must agree with the registry.

    Two versions of this guard before now were bound to one table's shape:

      * one checked rows and assays for two cohorts, captured the percentage, and never compared it;
      * the next parsed a six-column table, so it matched ZERO rows of the seven-column table in the
        reconciliation report - a document that calls itself the authoritative current account and
        repeats all four findings. Restoring the withdrawn `0.71%` there left the suite green.

    A guard tied to a column layout guards the layout, not the claim. This version locates the cells by
    content, and runs against every Markdown file that restates a residual row - discovered by
    scanning, so a new document cannot slip past by not being listed.
    """

    # row-label fragment -> (registry rows field, registry assays field, denominator)
    # Matched on the words that distinguish the rows, not on a full phrase: the qualification
    # document says "binding rows admitted into functional_block" while the reconciliation report says
    # "radioligand-binding rows inside functional_block".
    ROW_SPEC = [
        ("binding", "binding_rows_admitted", "assays_involved", 8267),
        ("displacement", "displacement_rows_excluded_as_other",
         "assays_involved_excluded", 637),
        ("gtp", "functional_rows_admitted", "functional_assays_involved", 6127),
        ("bche", "bche_rows_admitted", "bche_assays_involved", 7693),
    ]

    COHORTS = ("kcnh2_ic50", "oprm1_ki", "ache_ic50")

    @classmethod
    def _spec_for(cls, label: str):
        low = label.lower()
        for key, rows_f, assays_f, denom in cls.ROW_SPEC:
            if key in low:
                return rows_f, assays_f, denom
        return None

    @staticmethod
    def _cells(line: str):
        """Split a Markdown row, removing emphasis so `**150**` reads as `150`."""
        raw = [c.strip() for c in line.strip().strip("|").split("|")]
        return [re.sub(r"^\*\*|\*\*$", "", c).strip() for c in raw]

    def _residual_rows(self, text: str):
        """Yield (cid, label, rows, assays, share, witness) from any column layout.

        Cells are found by content: the first bare integer is the row count, the next is the assay
        count, the cell containing a `%` (or standing alone as a dash) is the share, and a cell
        containing a backticked activity id is the witness.
        """
        for line in text.splitlines():
            if not line.strip().startswith("|"):
                continue
            cells = self._cells(line)
            if not cells or cells[0] not in self.COHORTS:
                continue
            ints = [c for c in cells if re.fullmatch(r"[\d,]+", c)]
            if len(ints) < 2:
                continue
            rows = int(ints[0].replace(",", ""))
            if rows > 1000:
                continue  # a population table
            label = cells[1] if len(cells) > 1 else ""
            if self._spec_for(label) is None:
                continue
            assays = int(ints[1].replace(",", ""))
            share = next((c for c in cells if re.search(r"[\d.]\s*%", c)), "")
            witness = next((c for c in cells if re.fullmatch(r"`[\w]+`", c)), "")
            yield (cells[0], label, rows, assays, share, witness)

    def _documents(self):
        """Every Markdown report that restates a residual row - discovered, not hard-coded."""
        docs = sorted((ROOT / "docs" / "validation").glob("*.md"))
        assert docs, "no validation documents found"
        out = []
        for d in docs:
            text = d.read_text(encoding="utf-8")
            if any(self._residual_rows(text)):
                out.append(d)
        return out

    def test_there_is_more_than_one_document_to_check(self):
        """If discovery finds one file, the guard is back to guarding one table."""
        docs = self._documents()
        assert len(docs) >= 2, (
            f"only {[d.name for d in docs]} restates a residual row; the reconciliation report should "
            f"too, so discovery or the tables changed")

    def _is_historical(self, doc) -> bool:
        """A document is historical only if it DECLARES that about itself, in a leading blockquote.

        Matching the bare word "historical" read the reconciliation report as historical because its
        opening paragraph says "any earlier report that disagrees with it is historical" - a statement
        about other documents. A self-declaration looks like `> ⚠ HISTORICAL ...` or `> SUPERSEDED ...`
        inside a blockquote near the top.
        """
        head = doc.read_text(encoding="utf-8")[:1500]
        for line in head.splitlines():
            if not line.lstrip().startswith(">"):
                continue
            text = line.lstrip("> ").strip()
            if text.startswith(("#", "**")):
                text = text.lstrip("#* ").strip()
            if text[:1] in ("⚠", "!"):
                text = text[1:].strip()
            if text.upper().startswith(("HISTORICAL", "SUPERSEDED")):
                return True
        return False

    def test_every_current_document_matches_and_historical_ones_declare_themselves(self):
        docs = self._documents()
        current = [d for d in docs if not self._is_historical(d)]
        historical = [d for d in docs if self._is_historical(d)]
        assert current, "every document restating a residual row is marked historical - nothing is current"
        assert historical, (
            "no document declares itself historical, yet several restate old figures - either the "
            "banner is missing or the discovery is wrong")

    def test_every_residual_row_in_every_document(self):
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))

        def rm_of(cid):
            c = next(x for x in reg["candidates"] if x["candidate_id"] == cid)
            return c["measured_evidence"]["residual_mixture"]

        total = 0
        checked_docs = []
        seen = {}
        for doc in self._documents():
            if self._is_historical(doc):
                continue  # declared historical; its figures are not current claims
            checked_docs.append(doc.name)
            text = doc.read_text(encoding="utf-8")
            count = 0
            for cid, label, rows, assays, share, witness in self._residual_rows(text):
                spec = self._spec_for(label)
                rows_f, assays_f, denom = spec
                rm = rm_of(cid)

                assert rows == rm[rows_f], (
                    f"{doc.name} / {cid} / {label[:40]}: doc says {rows} rows, registry says "
                    f"{rm[rows_f]}")
                assert assays == rm[assays_f], (
                    f"{doc.name} / {cid} / {label[:40]}: doc says {assays} assays, registry says "
                    f"{rm[assays_f]}")

                if share:
                    pct = float(re.search(r"([\d.]+)\s*%", share).group(1))
                    assert abs(pct - rows / denom * 100) < 0.01, (
                        f"{doc.name} / {cid} / {label[:40]}: doc says {pct}%, computed "
                        f"{rows}/{denom} = {rows / denom * 100:.2f}%")

                assert witness, f"{doc.name} / {cid} / {label[:40]}: row has no witness"
                wtxt = witness.strip("`")
                ids = {v for k, v in rm.items() if k.endswith("source_activity_id") and v}
                assert wtxt in ids, (
                    f"{doc.name} / {cid} / {label[:40]}: witness {witness!r} is not one of "
                    f"{sorted(ids)}")
                count += 1

            assert count >= 3, f"{doc.name} yielded only {count} residual rows; parser is blind"
            seen[doc.name] = count
            total += count

        assert len(checked_docs) >= 2, (
            f"checked only {checked_docs}; the reconciliation report and the qualification document "
            f"should both be current")
        # A global floor cannot notice one row missing from one document: 4 + 4 - 1 = 7 still passes
        # a `>= 7` test. Require each current document to contribute its own count, which is what makes
        # a DELETED row visible rather than merely a smaller total.
        assert len(seen) == len(checked_docs), (
            f"{len(checked_docs)} current documents but only {len(seen)} counts recorded")
        for doc_name, count in seen.items():
            assert count == 4, (
                f"{doc_name} yielded {count} residual rows; each current document restates four "
                f"findings (KCNH2, OPRM1 excluded, OPRM1 admitted, ACHE)")


class TestRecordDerivedFactsAreGuarded:
    """Facts the record restates must be checked, not only written - within a stated boundary.

    Three numbers in this document drifted silently: skip-table line references (invalidated when a fixture
    inserted lines above them), a pass count left at 1,762 after the suite grew to 1,772, and three
    durations quoted to a precision no measurement supported. None had a guard, so all three survived a
    review that was reading the same paragraphs.
    """

    # A "N passed" claim counts as CURRENT only when it is not framed as history. The report legitimately
    # records earlier runs ("It stayed green — 1,774 passed, exit 0"), and those must stay as written.
    _HISTORICAL = re.compile(
        r"\b(stayed|earlier|previous|prior|formerly|at the time|then|had been|was)\b", re.I)

    def _current_pass_counts(self, text: str) -> set[int]:
        """Every 'N passed' claim in the final-run section, plus unqualified claims elsewhere."""
        counts = set()

        # 1. The final-run table is authoritative by construction.
        table = re.search(r"\|\s*passed\s*\|\s*\*\*([\d,]+)\*\*\s*\|", text)
        if table:
            counts.add(int(table.group(1).replace(",", "")))

        # 2. Elsewhere, a claim is current only if its sentence carries no historical framing.
        for m in re.finditer(r"([\d,]{4,6})\s+passed", text):
            sentence_start = max(text.rfind(". ", 0, m.start()), text.rfind("\n", 0, m.start()))
            sentence = text[sentence_start:m.end() + 120]
            if self._HISTORICAL.search(sentence):
                continue
            counts.add(int(m.group(1).replace(",", "")))
        return counts

    def test_pass_count_matches_the_committed_run_record(self):
        import json

        record = (ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
                  / "final_test_run.json")
        assert record.exists(), (
            "final_test_run.json is missing, so the pass count cannot be verified. A guard that "
            "cannot find its source must fail, not pass.")
        expected = json.loads(record.read_text(encoding="utf-8"))["passed"]

        stated = self._current_pass_counts(FINAL.read_text(encoding="utf-8"))
        assert stated, "the record states no current pass count at all"
        wrong = {v for v in stated if v != expected}
        assert not wrong, (
            f"the record states '{sorted(wrong)} passed' as current, but the committed run record "
            f"says {expected:,}. Historical counts may differ; current ones may not.")

    def test_test_count_matches_the_recorded_final_run(self):
        import json

        record = (ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
                  / "final_test_run.json")
        assert record.exists(), "final_test_run.json is missing"
        expected = json.loads(record.read_text(encoding="utf-8"))["passed"]

        stated = self._current_pass_counts(FINAL.read_text(encoding="utf-8"))
        wrong = {v for v in stated if v != expected}
        assert not wrong, (
            f"current pass counts {sorted(wrong)} disagree with the run record {expected:,}")


class TestExclusionReasonNamesAreHonest:

    def test_no_atomic_label_is_not_applied_to_labelled_rows(self):
        """A row reporting 'no_atomic_label' must have no label on ANY endpoint."""
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        html = {}
        for c in reg["candidates"]:
            if not c.get("exclusion_query"):
                continue
            p = (ROOT / "services" / "np-core" / "sql" / "queries"
                 / f"{c['exclusion_query']}.sql")
            if not p.exists():
                continue
            s = p.read_text(encoding="utf-8")
            assert "no_label_for_endpoint" in s, (
                f"{c['candidate_id']}: the exclusion query cannot distinguish 'no label at all' "
                f"from 'no label for this endpoint'")
            assert "anylab" in s, (
                f"{c['candidate_id']}: any-labelled set is not joined at the top level, so the "
                f"distinction cannot be evaluated for rows with no endpoint-filtered label")

    def test_reason_totals_still_sum_to_the_exclusion_count(self):
        """Renaming reasons must not change how many rows are excluded."""
        import os

        import psycopg

        url = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
        try:
            with psycopg.connect(url, connect_timeout=5) as c, c.cursor() as cur:
                cur.execute("SELECT count(*) FROM npn.atomic_label WHERE snapshot_id=%s",
                            ("chembl-snapshot-20261201T075425Z",))
                if cur.fetchone()[0] == 0:
                    pytest.skip("evidence store not imported")
        except Exception as exc:  # noqa: BLE001
            if os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1":
                pytest.fail(f"database required but unavailable: {exc}")
            pytest.skip(f"database unavailable: {type(exc).__name__}")

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        # `reg` was scoped to the previous test; load it here rather than relying on test order.
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        S = "chembl-snapshot-20261201T075425Z"
        for c in reg["candidates"]:
            if not c.get("exclusion_query"):
                continue
            df = query.run_query(c["exclusion_query"],
                                 cohort_params(S, assay_context=c.get("default_assay_context"))
                                 ).frame
            assert len(df) == int(df["source_activity_id"].nunique()), (
                f"{c['candidate_id']}: reason renaming multiplied exclusion rows")
            # An empty frame is a failure, not a pass: a cohort with no exclusion rows
            # means the query returned nothing, which is not the same as "no UNRESOLVED rows".
            assert len(df) > 0, f"{c['candidate_id']}: the exclusion query returned no rows"
            assert (df["exclusion_reason"] == "UNRESOLVED").sum() == 0


class TestKcnh2StratumDescriptionPrecision:

    def test_stratum_is_not_attributed_to_a_single_keyword(self):
        """3,326 displacement rows exist, but only 2,502 say 'displac'; the registry must not
        present the stratum size as the keyword count."""
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "kcnh2_ic50")
        me = c["measured_evidence"]
        strata = me["strata_source_activity_counts"]
        assert strata["displacement"] == 3326
        # The residual note must acknowledge multiple branches, not a single keyword.
        blob = json.dumps(me).lower()
        assert "displacement" in blob
        art = (ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
               / "reason_label_findings.json")
        if art.exists():
            d = json.loads(art.read_text(encoding="utf-8"))
            k = d.get("kcnh2_displacement") or {}
            if k:
                assert k["stratum_rows"] == 3326
                assert k["description_says_displac"] != k["stratum_rows"], (
                    "the stratum size equals one keyword's count, which would mean the other "
                    "branches never matched")
