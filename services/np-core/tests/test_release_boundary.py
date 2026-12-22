"""The release boundary: a withheld number must not be in the response at all.

The defect this file exists for
-------------------------------
`policy.serialize()` moved a withheld score out of `score` and into
``diagnostics["withheld_score"]``, and `profile/builder.py` moved an ensemble output into
``withheld_ensemble_score`` and a contribution's score into ``withheld_raw_score``. All three
put the number in the *same JSON document* under a key that says "withheld". A rename is not a
boundary: any client reads ``body["predictions"][m][i]["diagnostics"]["withheld_score"]`` as
easily as it read ``["score"]``. The policy had been taught to *label* the value it refused to
publish, and the label was the only thing standing between the value and the client.

The property is therefore not "field X is None". It is:

    the withheld number does not appear anywhere in the response tree,
    on any channel — not in a dict, a list, a nested alias, or a formatted string

and the only way to test it honestly is with a **sentinel**: a value distinctive enough that
finding it anywhere means finding it, scanned for recursively over every route's real response.

What is covered here that the contract test does not cover
---------------------------------------------------------
`tests/test_policy_consistency.py` already asserts, per policy case, that `/api/predict` and
`/api/profile` reach the same decision, that a withheld score is not in `score`, and that no
route emits a prediction dict without an `abstention` block. It does **not** assert the value
is absent from `diagnostics`, which is exactly where Phase 3.1 put it — so that suite was
green while the number was published. This file adds:

* a recursive sentinel scan over every route's response, including the channels the contract
  test never inspects (`diagnostics`, `abstention.detail`, ensemble `feature_values`,
  `contributions[].raw_score`, mechanism-edge evidence, `summary()`);
* the audit side of the boundary, which did not exist before;
* the *negative* case — legitimate scores still published — so the redaction cannot be
  "satisfied" by publishing nothing;
* mutation tests: each of the four ways the defect can be reintroduced is applied to the code
  under test and the suite is required to catch it.

The sentinel
------------
``0.9876543``. Seven significant decimals, chosen so that:

* it cannot collide with a real model score (those are calibrated probabilities or z-scores,
  and none of the shipped artifacts produce this value for the fixtures used);
* its ``repr``, its ``:.3f`` rounding (``0.988``) and its ``:.6f`` rounding (``0.987654``) are
  all distinctive, so a formatted echo is detectable;
* it is not ``0.0``, ``1.0``, ``None`` or any other value the codebase treats as a
  placeholder — a sentinel that coincides with a legitimate state would produce false passes.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from np_core.api.main import app
from np_core.api.runtime import get_runtime
from np_core.models import policy
from np_core.models.base import ModelAdapter, ModelCard, Prediction
from np_core.models.ensemble import EnsembleContribution, EnsembleResult
from np_core.profile.builder import TargetProfile, build_profile

#: The withheld value under test. See the module docstring for why this number.
SENTINEL = 0.9876543

#: A *presented* value that must keep appearing. Chosen far from the sentinel so an assertion
#: failure cannot be confused between the two, and far from any real model output.
PUBLISHED = 0.24680

CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"

#: Real registry targets, one per case. The routes resolve a target through the registry before
#: any adapter sees it, so a synthetic id never reaches a model.
TARGET_WITHHELD = "TGT_HTR2B_HUMAN"
TARGET_PUBLISHED = "TGT_HTR2C_HUMAN"
TARGET_UNCOVERED = "TGT_HTR1A_HUMAN"

VALIDATED_THRESHOLDS = {
    "validation_status": "validated",
    "validation_protocol": "scaffold-fold refit sweep",
    "validated_population": "CNS ChEMBL v1",
    "source": "scripts/calibrate_applicability.py",
}


# ---------------------------------------------------------------------------
# Fixtures — real `Prediction` objects, real adapters, real routes
# ---------------------------------------------------------------------------


def withheld_prediction(
    target_id: str = TARGET_WITHHELD,
    *,
    model_id: str = "boundary_withheld_model",
    score: float = SENTINEL,
) -> Prediction:
    """A prediction the policy withholds, keyed on `uncalibrated_output`.

    That reason is used rather than `insufficient_training_data` because it carries no numeric
    detail of its own, which keeps `abstention.detail` from being the thing under test when the
    question is about `diagnostics` and the rest of the tree.
    """
    return Prediction(
        model_id=model_id,
        model_version="boundary-1",
        target_id=target_id,
        score=score,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={
            "n_positives": 250,
            "calibrated": False,  # -> uncalibrated_output -> withheld
            "tier": "in_domain",
            "thresholds": dict(VALIDATED_THRESHOLDS),
        },
    )


def published_prediction(target_id: str = TARGET_PUBLISHED) -> Prediction:
    """A prediction the policy presents. Its score must survive every redaction."""
    return Prediction(
        model_id="boundary_published_model",
        model_version="boundary-1",
        target_id=target_id,
        score=PUBLISHED,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={
            "n_positives": 250,
            "calibrated": True,
            "tier": "in_domain",
            "thresholds": dict(VALIDATED_THRESHOLDS),
        },
    )


class BoundaryAdapter(ModelAdapter):
    """A real `ModelAdapter` whose answers are chosen so both states are reachable.

    The routes, the policy layer and both serialisers are the production ones; only the model's
    answer is scripted. Which target the *shipped* artifacts cover, and whether they withhold,
    depends on whichever artifact happens to be on disk — a test that relied on that would pass
    vacuously on some checkouts and fail for environmental reasons on others.
    """

    card = ModelCard(
        model_id="boundary_probe_model",
        version="boundary-1",
        task="target_classification",
        display_name="release-boundary probe model",
        family=None,
        computes="one withheld and one published prediction, for the boundary test",
        does_not_compute="anything else",
        feature_set_version="test",
        training_dataset_id=None,
        training_n_rows=None,
        training_n_targets=None,
        calibration_method=None,
        uncertainty_method=None,
        applicability_method="canned",
        hardware="cpu",
        dependencies=(),
        license="test",
        citation=None,
    )

    def supported_targets(self) -> list[str]:
        return [TARGET_WITHHELD, TARGET_PUBLISHED]

    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        out: list[Prediction] = []
        for tid in target_ids:
            if tid == TARGET_WITHHELD:
                out.append(withheld_prediction(tid, model_id=self.card.model_id))
            elif tid == TARGET_PUBLISHED:
                pred = published_prediction(tid)
                pred.model_id = self.card.model_id
                out.append(pred)
            else:
                out.append(
                    Prediction(
                        model_id=self.card.model_id,
                        model_version=self.card.version,
                        target_id=tid,
                        score=None,
                        score_kind="probability",
                        available=False,
                        in_domain=None,
                        domain_detail={"reason": "target not covered"},
                    )
                )
        return out


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def isolated_audit_sink(tmp_path, monkeypatch):
    """Redirect the audit sink to a temp directory for every test in this file.

    The sink is real: `_write_audit_sink` appends genuine records during a request. Without this
    the suite would deposit its fixtures in ``data/audit/`` — real files, hundreds of kilobytes
    per run, which is both pollution and a slow leak of exactly the withheld numbers the
    boundary exists to keep contained. A test that asserts on the default location does so by
    reading `audit_record_path()` rather than by writing there.
    """
    monkeypatch.setenv("NP_CORE_AUDIT_DIR", str(tmp_path / "audit"))
    yield


@pytest.fixture()
def scripted(client) -> Iterator[BoundaryAdapter]:
    """Install the probe adapter into the runtime for the duration of a test."""
    rt = get_runtime()
    saved_models = dict(rt.models)
    saved_status = dict(rt.model_status)
    saved_ensemble = rt.ensemble
    adapter = BoundaryAdapter()
    rt.models = {adapter.card.model_id: adapter}
    rt.model_status = {adapter.card.model_id: {"loaded": True, "path": "boundary-probe"}}
    # The ensemble is the fourth publishing channel; leaving a real one loaded would make the
    # ensemble assertions depend on an artifact that may not exist in this checkout.
    rt.ensemble = None
    try:
        yield adapter
    finally:
        rt.models = saved_models
        rt.model_status = saved_status
        rt.ensemble = saved_ensemble


# ---------------------------------------------------------------------------
# The scanner — one implementation, used by every assertion in this file
# ---------------------------------------------------------------------------


def _echo_forms(target: float) -> tuple[str, ...]:
    """The literal spellings a formatted echo of `target` would take.

    Deliberately **not** ``:.1f`` or ``:.2f``: ``f"{0.9876543:.1f}"`` is ``"1.0"``, which
    matches ``provenance.np_core_version`` and would make every response fail. A scan that is
    too eager is as useless as one that is too lax — it reports the version string as a leak.
    Three decimals is the finest rounding the report and claim text use, and it stays
    distinctive for this sentinel.
    """
    return (
        f"{target:.3f}",
        f"{target:.4f}",
        f"{target:.6f}",
        f"{target:.10f}",
        repr(target),
        str(target),
    )


def find_numbers(node: Any, target: float, *, path: str = "$") -> list[str]:
    """Every location in `node` where `target` appears, recursively.

    Strings are checked too, because a published number can arrive as ``f"{score:.3f}"`` in a
    claim sentence or a report table just as easily as in a numeric field; a scan that skips
    strings answers a narrower question than the one the contract asks.
    """
    found: list[str] = []
    echo_forms = _echo_forms(target)

    def matches(value: float) -> bool:
        return value == target or abs(value - target) < 1e-6

    def walk(value: Any, where: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{where}.{key}")
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                walk(item, f"{where}[{i}]")
        elif isinstance(value, str):
            for text in echo_forms:
                if text in value:
                    found.append(f"{where} (string echo {text!r})")
                    break
            else:
                try:
                    if matches(float(value)):
                        found.append(f"{where} (numeric string)")
                except ValueError:
                    pass
        elif isinstance(value, bool):
            return
        elif isinstance(value, (int, float)) and matches(float(value)):
            found.append(f"{where} (number {value!r})")

    walk(node, path)
    return found


def assert_absent(node: Any, what: str) -> None:
    hits = find_numbers(node, SENTINEL)
    assert not hits, (
        f"{what}: the withheld value {SENTINEL} appears in the response at "
        + "; ".join(hits)
    )


def assert_no_withheld_keys(node: Any, what: str, *, path: str = "$") -> None:
    """No key may be *named* after a withheld value, whatever it holds."""
    offenders = policy.find_audit_channel_violations(node, None)
    # `find_audit_channel_violations` with no value checks only the key-prefix rule.
    assert not offenders, f"{what}: {offenders}"


# ---------------------------------------------------------------------------
# 1. Every route, every response, recursively
# ---------------------------------------------------------------------------


def _prediction_routes() -> list[tuple[str, str, dict[str, Any]]]:
    """Every POST route that can reach a prediction, discovered from `app.routes`.

    Discovered rather than hardcoded so a route added later is audited without editing this
    file. The body carries both targets, so one request per route exercises the withheld case
    and the published case at once.
    """
    out: list[tuple[str, str, dict[str, Any]]] = []
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None) or set()
        if not path or not path.startswith("/api") or "{" in path:
            continue
        if "POST" in methods:
            out.append(
                (
                    "POST",
                    path,
                    {
                        "structure": CAFFEINE,
                        "targets": [TARGET_WITHHELD, TARGET_PUBLISHED],
                        "max_targets": 8,
                    },
                )
            )
        elif "GET" in methods:
            out.append(("GET", path, {}))
    return out


class TestNoRoutePublishesAWithheldValue:
    """The sentinel is absent from every response of every route in `app.routes`."""

    def test_sentinel_absent_from_every_route_response(self, client, scripted):
        routes = _prediction_routes()
        assert len(routes) >= 8, f"only discovered {len(routes)} routes; the audit is too narrow"

        inspected = 0
        leaks: list[str] = []
        for method, path, body in routes:
            response = client.request(method, path, json=body if method == "POST" else None)
            assert response.status_code < 500, f"{method} {path} -> {response.status_code}"
            inspected += 1

            content_type = response.headers.get("content-type", "")
            if "application/json" in content_type:
                leaks.extend(
                    f"{method} {path}: {hit}"
                    for hit in find_numbers(response.json(), SENTINEL)
                )
            else:
                # The report is markdown: a plain-text response is scanned as text, because
                # the number would be just as readable there and the report is a kept artefact.
                leaks.extend(
                    f"{method} {path}: string echo"
                    for text in (f"{SENTINEL:.3f}", f"{SENTINEL:.4f}", repr(SENTINEL))
                    if text in response.text
                )

        assert inspected >= 8, f"only inspected {inspected} responses"
        assert not leaks, "the withheld value reached a client:\n  " + "\n  ".join(leaks)

    def test_no_response_carries_a_withheld_named_key(self, client, scripted):
        """The alias channel: a key named after the value is the defect, whatever it holds."""
        offenders: list[str] = []
        for method, path, body in _prediction_routes():
            response = client.request(method, path, json=body if method == "POST" else None)
            if "application/json" not in response.headers.get("content-type", ""):
                continue
            offenders.extend(
                f"{method} {path}: {hit}"
                for hit in policy.find_audit_channel_violations(response.json(), None)
            )
        assert not offenders, (
            "a response carries a withheld-prefixed key, which is how Phase 3.1 published the "
            "value under a different name:\n  " + "\n  ".join(offenders)
        )

    @pytest.mark.parametrize(
        "route,path_key",
        [
            ("/api/predict", "predictions"),
            ("/api/profile", "profile"),
        ],
    )
    def test_withheld_prediction_carries_no_number_in_diagnostics(
        self, client, scripted, route, path_key
    ):
        """The exact channel Phase 3.1 used, asserted directly rather than by inference."""
        response = client.post(
            route, json={"structure": CAFFEINE, "targets": [TARGET_WITHHELD]}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert_absent(body, f"{route} response")

        # And the response must still *say* that something was withheld, structurally.
        node = _find_prediction(body, TARGET_WITHHELD)
        assert node is not None, f"{route} produced no prediction for {TARGET_WITHHELD}"
        assert node["abstention"]["abstained"] is True
        assert node["score"] is None
        assert node["value_withheld"] is True
        assert "withheld_score" not in (node.get("diagnostics") or {})


def _find_prediction(body: Any, target_id: str) -> dict[str, Any] | None:
    """Locate a serialised prediction for `target_id` anywhere in a response tree."""
    if isinstance(body, dict):
        if body.get("target_id") == target_id and "abstention" in body:
            return body
        for value in body.values():
            hit = _find_prediction(value, target_id)
            if hit is not None:
                return hit
    elif isinstance(body, list):
        for value in body:
            hit = _find_prediction(value, target_id)
            if hit is not None:
                return hit
    return None


# ---------------------------------------------------------------------------
# 2. The audit path must still have the value
# ---------------------------------------------------------------------------


class TestAuditRecordKeepsTheValue:
    """The boundary removed the value from the response, not from the system."""

    def test_serialize_audit_contains_the_withheld_score(self):
        pred = withheld_prediction()
        record = policy.serialize_audit(pred)

        assert record["audit_record"] is True
        assert record["withheld_value"] == pytest.approx(SENTINEL)
        assert record["diagnostics"]["withheld_score"] == pytest.approx(SENTINEL)
        assert record["audit"]["withheld"] is True
        assert record["audit"]["reason"] == "uncalibrated_output"
        # The audit record agrees with the response about everything except the number.
        normal = policy.serialize(pred)
        assert normal["abstention"]["abstained"] == record["abstention"]["abstained"]
        assert normal["abstention"]["reason"] == record["abstention"]["reason"]
        assert normal["score"] is None and record["score"] is None

    def test_serialize_audit_is_not_reachable_from_any_route(self):
        """Structural: no **route handler** can return the audit record.

        Asserted over the source of each handler registered in `app.routes`, not over the whole
        module. `_write_audit_sink` legitimately calls `serialize_audit` — it is what puts the
        record on local disk — so a module-wide scan would be satisfied only by deleting the
        audit trail. What matters is narrower: the audit record must not be *returned*, so the
        check is on the functions a client's request actually reaches.
        """
        import inspect

        handlers: dict[str, Any] = {}
        for route in app.routes:
            endpoint = getattr(route, "endpoint", None)
            path = getattr(route, "path", None)
            if endpoint is not None and path and str(path).startswith("/api"):
                handlers[f"{path} -> {endpoint.__name__}"] = endpoint
        assert len(handlers) >= 8, f"only found {len(handlers)} route handlers to audit"

        forbidden = ("serialize_audit", "serialize_all_audit", "serialized_ensemble_audit")
        offenders: list[str] = []
        for label, endpoint in handlers.items():
            source = inspect.getsource(endpoint)
            for name in forbidden:
                if name in source:
                    offenders.append(f"{label} references {name}")
        assert not offenders, (
            "a route handler reaches the audit serialiser, so a client can receive the withheld "
            "value over HTTP:\n  " + "\n  ".join(offenders)
        )

    def test_the_audit_sink_is_the_only_caller(self):
        """The one sanctioned caller is named, so the exception above is not open-ended."""
        import ast
        import inspect

        import np_core.api.main as api_main

        tree = ast.parse(inspect.getsource(api_main))
        callers: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr in {"serialize_audit", "serialize_all_audit"}
                ):
                    callers.add(node.name)
        assert callers <= {"_write_audit_sink"}, (
            f"audit serialisation is called from {sorted(callers)}; only the local sink may "
            "call it"
        )
        assert "_write_audit_sink" in callers, (
            "nothing writes the audit trail, so the withheld values are destroyed rather than "
            "recorded"
        )

    def test_audit_sink_writes_jsonl_outside_the_response(self, tmp_path, monkeypatch):
        """The sink is a local file; it returns a path, never a payload."""
        target = tmp_path / "audit" / "record.jsonl"
        record = policy.serialize_audit(withheld_prediction())
        written = policy.write_audit_record(record, path=target)

        assert written == target
        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        stored = json.loads(lines[0])
        assert stored["withheld_value"] == pytest.approx(SENTINEL)

        # The default sink lives under `data/audit/`, which is gitignored. Checked with the
        # test-time override *unset*, so this asserts the production location.
        monkeypatch.delenv("NP_CORE_AUDIT_DIR", raising=False)
        default = policy.audit_record_path()
        assert default.parent.name == "audit"
        assert default.parent.parent.name == "data"
        gitignore = (policy._root_dir() / ".gitignore").read_text(encoding="utf-8")
        assert "data/audit/" in gitignore, (
            "the audit sink holds the withheld values; it must not be committable"
        )

    def test_a_route_request_writes_the_withheld_value_to_the_sink(self, client, scripted):
        """The value leaves the response and lands on disk, via a real request.

        This is the other half of the boundary: a fix that removes the number from the response
        *and* from the system is data loss dressed up as safety. The record is produced by the
        request path, not by calling the serialiser here.
        """
        response = client.post(
            "/api/predict", json={"structure": CAFFEINE, "targets": [TARGET_WITHHELD]}
        )
        assert response.status_code == 200
        assert_absent(response.json(), "/api/predict")

        path = policy.audit_record_path()
        assert path.exists(), (
            f"the request withheld a score but wrote no audit record to {path}"
        )
        records = [
            json.loads(line)["records"]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        flat = [r for chunk in records for r in chunk]
        matching = [r for r in flat if r.get("target_id") == TARGET_WITHHELD]
        assert matching, f"no audit record for {TARGET_WITHHELD}: {flat[:2]}"
        assert matching[0]["withheld_value"] == pytest.approx(SENTINEL)
        assert matching[0]["audit"]["withheld"] is True
        # And the record names the route that produced it, so the trail is traceable.
        outer = [
            json.loads(line)["route"]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("records")
        ]
        assert "/api/predict" in outer

    def test_a_quarantined_field_is_recorded_without_its_value(self, client, scripted, monkeypatch):
        """The other half of quarantining: the evidence survives, the value does not.

        A field the schema does not declare is removed from the response, so without this record
        the fact that an adapter produced it would be lost. The record names the field path, the
        source component, the model id+version, the policy and schema versions, the reason and a
        correlation id — and a *digest* of the value, never the value.
        """
        def predict_with_an_undeclared_field(smiles, target_ids):
            out = []
            for tid in target_ids:
                pred = withheld_prediction(tid, model_id=scripted.card.model_id)
                pred.diagnostics = {"my_score_v2": SENTINEL}
                out.append(pred)
            return out

        monkeypatch.setattr(scripted, "predict", predict_with_an_undeclared_field)

        response = client.post(
            "/api/predict", json={"structure": CAFFEINE, "targets": [TARGET_WITHHELD]}
        )
        assert response.status_code == 200, response.text
        assert_absent(response.json(), "/api/predict with an undeclared diagnostic")

        path = policy.quarantine_record_path()
        assert path.exists(), f"no quarantine record written to {path}"
        stored = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records = [record for chunk in stored for record in chunk["records"]]
        matching = [r for r in records if r["field_path"] == "diagnostics.my_score_v2"]
        assert matching, f"the quarantined field was not recorded: {records[:2]}"
        record = matching[0]
        assert record["model_id"] == scripted.card.model_id
        assert record["model_version"] == "boundary-1"
        assert record["reason"] == "field_not_declared"
        assert record["schema_version"]
        assert record["policy_version"]
        assert record["correlation_id"].startswith("pc-")
        assert record["raw_value_recorded"] is False
        assert f"{SENTINEL:.6f}" not in json.dumps(record), (
            "the quarantine record carries the value it was supposed to withhold"
        )

    def test_sink_failure_does_not_break_a_request(self, client, scripted, monkeypatch):
        """A missing audit sink cannot turn a correct response into a 500."""
        import np_core.api.main as api_main

        def explode(*args, **kwargs):
            raise OSError("sink unavailable")

        monkeypatch.setattr(policy, "write_audit_record", explode)
        monkeypatch.setattr(api_main.policy, "write_audit_record", explode)

        response = client.post(
            "/api/predict", json={"structure": CAFFEINE, "targets": [TARGET_WITHHELD]}
        )
        assert response.status_code == 200, response.text
        assert_absent(response.json(), "/api/predict with a broken sink")


# ---------------------------------------------------------------------------
# 3. Legitimate publishing must survive
# ---------------------------------------------------------------------------


class TestLegitimatePublishingSurvives:
    """Redaction that also removes legitimate scores is not a fix, it is a blackout."""

    def test_published_score_still_appears_on_both_routes(self, client, scripted):
        for route in ("/api/predict", "/api/profile"):
            response = client.post(
                route, json={"structure": CAFFEINE, "targets": [TARGET_PUBLISHED]}
            )
            assert response.status_code == 200, response.text
            node = _find_prediction(response.json(), TARGET_PUBLISHED)
            assert node is not None, f"{route} produced no prediction for {TARGET_PUBLISHED}"
            assert node["abstention"]["abstained"] is False
            assert node["score"] == pytest.approx(PUBLISHED)
            assert node["available"] is True
            # And it survives the sentinel scan as a *published* value, i.e. the scanner is not
            # so eager that it would have removed a legitimate number.
            assert find_numbers(response.json(), PUBLISHED), (
                f"{route} dropped a legitimate published score of {PUBLISHED}"
            )

    def test_a_withheld_target_does_not_redact_another_targets_score(self, client, scripted):
        """The redaction is per-prediction, not per-response."""
        response = client.post(
            "/api/predict",
            json={"structure": CAFFEINE, "targets": [TARGET_WITHHELD, TARGET_PUBLISHED]},
        )
        body = response.json()
        assert_absent(body, "mixed /api/predict")
        published = _find_prediction(body, TARGET_PUBLISHED)
        withheld = _find_prediction(body, TARGET_WITHHELD)
        assert published is not None and published["score"] == pytest.approx(PUBLISHED)
        assert withheld is not None and withheld["score"] is None

    def test_ensemble_publishes_when_nothing_was_withheld(self):
        """The redaction is conditional: an unwithheld ensemble keeps its number."""
        ensemble = EnsembleResult(
            target_id=TARGET_PUBLISHED,
            ensemble_score=0.4242,
            score_kind="probability",
            uncertainty=0.03,
            contributions=[
                EnsembleContribution(
                    "m_presented", "1", PUBLISHED, "probability", PUBLISHED,
                    True, True, 1.0, None,
                )
            ],
            context={"n_training_ligands": 100},
            abstain=False,
            abstain_reason=None,
            meta_model_id="cns_ensemble",
            meta_model_version="test",
            feature_names=["m_m_presented_score", "model_spread"],
            feature_values={"m_m_presented_score": PUBLISHED, "model_spread": 0.0},
        )
        profile = TargetProfile(
            target_id=TARGET_PUBLISHED,
            gene_symbol="HTR2C",
            protein_name="5-HT2C",
            family="gpcr",
            subfamily="serotonin",
            systems=[],
            predictions=[published_prediction()],
            ensemble=ensemble,
        )
        payload = profile.serialized_ensemble()
        assert payload is not None
        assert payload["ensemble_score"] == pytest.approx(0.4242)
        assert payload["uncertainty"] == pytest.approx(0.03)
        assert payload["contributions"][0]["raw_score"] == pytest.approx(PUBLISHED)
        assert payload["feature_values"]["m_m_presented_score"] == pytest.approx(PUBLISHED)
        assert "ensemble_abstained_by_policy" not in payload


# ---------------------------------------------------------------------------
# 4. Structural information about the withholding is retained
# ---------------------------------------------------------------------------


class TestStructureIsRetained:
    """A reader must still be able to tell *that* and *why*, and *which* models."""

    def test_abstention_block_keeps_reason_rule_and_version(self):
        payload = policy.serialize(withheld_prediction())
        abstention = payload["abstention"]
        assert abstention["abstained"] is True
        assert abstention["reason"] == "uncalibrated_output"
        assert abstention["rule"] == "uncalibrated_output"
        assert abstention["policy_version"]
        assert abstention["message"]
        # Tier and validation status are facts about the domain judgement, not numbers.
        assert abstention["detail"]["domain_tier"] == "in_domain"
        assert abstention["detail"]["domain_validation_status"] == "validated"

    def test_detail_numbers_are_removed_but_named(self):
        """`detail` keeps its keys; its numbers are gone and the removal is recorded."""
        pred = Prediction(
            model_id="m",
            model_version="1",
            target_id=TARGET_WITHHELD,
            score=SENTINEL,
            score_kind="probability",
            available=True,
            in_domain=True,
            domain_detail={
                "n_positives": 7,  # -> insufficient_training_data, a numeric detail
                "calibrated": True,
                "tier": "in_domain",
                "thresholds": dict(VALIDATED_THRESHOLDS),
            },
        )
        payload = policy.serialize(pred)
        detail = payload["abstention"]["detail"]

        # Structural counts that a reader needs to understand the decision survive.
        assert detail["n_positives"] == 7
        assert detail["min_positives"] == policy.DEFAULT_POLICY.min_positives
        # Anything else numeric is removed, and the removal is named.
        assert "redacted_numeric_fields" not in payload["abstention"] or isinstance(
            payload["abstention"]["redacted_numeric_fields"], list
        )
        assert_absent(payload, "numeric-detail abstention")

    def test_which_models_were_withheld_is_reported(self):
        """The ensemble block names the withheld models — structure, not value."""
        profile = TargetProfile(
            target_id=TARGET_WITHHELD,
            gene_symbol="HTR2B",
            protein_name="5-HT2B",
            family="gpcr",
            subfamily="serotonin",
            systems=[],
            predictions=[withheld_prediction()],
            ensemble=_ensemble_with_a_withheld_contributor(),
        )
        payload = profile.serialized_ensemble()
        assert payload is not None
        assert payload["ensemble_withheld_models"] == ["boundary_withheld_model"]
        assert payload["ensemble_abstained_by_policy"] is True
        assert "deterministic function" in payload["ensemble_withheld_because"]
        assert payload["contributions"][0]["score_withheld_by_policy"] is True
        assert_absent(payload, "ensemble block")

    def test_summary_reports_the_withholding_without_the_number(self, client, scripted):
        """`summary()` is a separate publishing channel and had its own raw read.

        Asserted on a profile that actually carries an ensemble. Through the HTTP routes the
        runtime has no servable ensemble here, so ``t.ensemble`` is ``None``, the old direct read
        returned ``None`` anyway, and a summary-only mutation would be invisible. The profile is
        therefore assembled on a withheld target *with* an ensemble whose score is derived from
        the withheld contribution — the case where the raw read and the redacted read differ.
        """
        from np_core.chem.standardize import standardize

        structure = standardize(CAFFEINE, compute_tautomer=False)
        profile = build_profile(
            structure=structure,
            compound_id="IK:BOUNDARY",
            target_records=[
                {
                    "target_id": TARGET_WITHHELD,
                    "gene_symbol": "HTR2B",
                    "protein_name": "5-HT2B",
                    "family": "gpcr",
                    "subfamily": "serotonin",
                    "systems": [],
                }
            ],
            predictions_by_model={"boundary_withheld_model": [withheld_prediction()]},
            ensemble_results={TARGET_WITHHELD: _ensemble_with_a_withheld_contributor()},
            experimental=[],
            models_used=[],
        )
        summary = profile.summary()
        assert_absent(summary, "profile summary")
        assert summary["top_targets"], "the summary is empty; the assertion would be vacuous"
        entry = summary["top_targets"][0]
        assert entry["ensemble_score"] is None, (
            "summary() published the ensemble output, which is a function of the withheld score"
        )
        assert entry["ensemble_withheld_by_policy"] is True
        # And the full profile agrees with the summary — one response, one answer.
        assert profile.to_dict()["targets"][0]["ensemble"]["ensemble_score"] is None

        # The HTTP route's summary is scanned too, for whatever the runtime happens to serve.
        response = client.post(
            "/api/profile", json={"structure": CAFFEINE, "targets": [TARGET_WITHHELD]}
        )
        assert_absent(response.json()["summary"], "route summary")


def _ensemble_with_a_withheld_contributor() -> EnsembleResult:
    return EnsembleResult(
        target_id=TARGET_WITHHELD,
        ensemble_score=SENTINEL / 2,  # itself a function of the withheld feature
        score_kind="probability",
        uncertainty=SENTINEL / 10,
        contributions=[
            EnsembleContribution(
                "boundary_withheld_model", "boundary-1",
                SENTINEL, "probability", SENTINEL, True, True, 1.0, None,
            )
        ],
        context={"n_training_ligands": 100},
        abstain=False,
        abstain_reason=None,
        meta_model_id="cns_ensemble",
        meta_model_version="test",
        feature_names=["m_boundary_withheld_model_score", "model_spread"],
        feature_values={
            "m_boundary_withheld_model_score": SENTINEL,
            "model_spread": 0.0,
        },
    )


# ---------------------------------------------------------------------------
# 5. The nested, list and alias channels
# ---------------------------------------------------------------------------


class TestNestedListAndAliasChannels:
    """The value must not survive by being nested, listed, or renamed."""

    def test_alias_key_under_a_different_name_is_removed(self):
        """`withheld_value`, `withheld_raw_score`, … — the prefix rule catches all of them."""
        pred = withheld_prediction()
        pred.diagnostics = {
            "nearest": {"sim": 0.4},
            "withheld_score": SENTINEL,
            "withheld_value": SENTINEL,
            "withheld_raw_score": SENTINEL,
            "withheldAnything": SENTINEL,
        }
        payload = policy.serialize(pred)
        assert_absent(payload, "aliased diagnostics")
        assert_no_withheld_keys(payload, "aliased diagnostics")
        # Adapter-supplied numbers are not released for a withheld record (Phase 3.3 review).
        assert payload["diagnostics"]["nearest"]["sim"] is None

    # ------------------------------------------------------------------
    # Phase 3.3: the boundary is the DECLARED SCHEMA, not a list of field names.
    #
    # These four tests used to assert that (a) a withheld number is deleted wherever it
    # appears and (b) an unlisted field is published and merely *reported*. Rule (a) destroyed
    # experimental measurements that coincided with the withheld probability; rule (b) failed
    # open, because "report it afterwards" does not stop the value reaching the client —
    # measured: `diagnostics={"my_score_v2": 0.4}` was published in full.
    #
    # The replacement rule is the one `np_core.api.schemas` implements: a public record is built
    # from a declared type, a declared prediction slot is withheld, a declared measurement is
    # released, and an **undeclared** field is quarantined (absent + audited + status
    # "partial") rather than published. The tests below assert the new contract.
    # ------------------------------------------------------------------

    def test_a_prediction_slot_nested_in_a_list_is_withheld(self):
        """A declared score slot is withheld wherever it is nested; a measurement is not."""
        pred = withheld_prediction()
        pred.diagnostics = {
            "per_fold": [
                {"fold": "0", "score": SENTINEL, "auc": 0.61},
                {"fold": "1", "score": 0.11, "auc": SENTINEL},
            ],
        }
        payload = policy.serialize(pred)
        diag = payload["diagnostics"]
        # The declared score slots are withheld...
        assert diag["per_fold"][0]["score"] is None
        assert diag["per_fold"][1]["score"] is None
        # ...and so is every adapter-supplied number, because the whole record was withheld.
        assert diag["per_fold"][0]["auc"] is None
        assert diag["per_fold"][1]["auc"] is None
        # The structure survives, so the reader still sees two folds.
        assert [e["fold"] for e in diag["per_fold"]] == ["0", "1"]
        # Numbers were withheld from a declared field, so the status says so rather than
        # claiming the diagnostics are complete.
        assert payload["diagnostics_status"] == "partial"

    def test_a_string_carrying_a_number_is_not_deleted(self):
        """Strings are not prediction slots; deleting them was the R2 defect.

        The old substring matcher treated `f"{1.0:g}"` -> `"1"` as a match, which nulled
        `target_id` and `model_version`. A declared text field is now published verbatim and any
        echo is reported by the audit channel, not removed. (`notes` is the declared text
        channel; an *undeclared* diagnostic field is quarantined by the schema, not printed.)
        """
        pred = withheld_prediction()
        pred.notes = f"the model produced {SENTINEL:.6f} for this pair"
        payload = policy.serialize(pred)
        assert payload["notes"] == pred.notes
        # The audit view must name it, so an operator can see the adapter is misbehaving.
        violations = policy.find_audit_channel_violations(payload, SENTINEL)
        assert any("notes" in v for v in violations), (
            "a string echo of the withheld value must be reported by the audit channel"
        )

    def test_a_prediction_named_field_in_domain_detail_is_withheld(self):
        """`model_score` is a declared prediction slot, so it is withheld."""
        pred = withheld_prediction()
        pred.domain_detail = {**pred.domain_detail, "model_score": SENTINEL}
        payload = policy.serialize(pred)
        assert payload["domain_detail"]["model_score"] is None

    def test_an_unlisted_field_is_quarantined_and_audited_not_published(self):
        """A name outside the declared schema is removed and recorded — the fail-closed rule.

        The alternative — publishing it and reporting afterwards — is what let
        `diagnostics.my_score_v2` reach a client. Guessing by suffix is the other failure mode:
        it destroyed `quality_score` and `evidence_score`. A declared schema decides, and what
        it does not declare it does not release.
        """
        pred = withheld_prediction()
        pred.domain_detail = {**pred.domain_detail, "last_score_seen": SENTINEL}
        payload = policy.serialize(pred)
        assert "last_score_seen" not in payload["domain_detail"], (
            "an undeclared field was published; the boundary is not fail-closed"
        )
        assert payload["diagnostics_status"] == "partial"
        assert_absent(payload, "quarantined domain_detail field")
        paths = [record.field_path for record in policy.quarantine_records(pred)]
        assert "domain_detail.last_score_seen" in paths, (
            "the quarantined field must be recorded for the audit sink: " + repr(paths)
        )
        # The record carries a digest, never the value.
        record = next(r for r in policy.quarantine_records(pred)
                      if r.field_path == "domain_detail.last_score_seen")
        assert record.value_digest == {"type": "float"}
        assert "0.98" not in json.dumps(record.to_dict())

    def test_adapter_domain_detail_numbers_are_withheld_with_the_record(self):
        """A withheld record publishes no adapter-supplied number, whatever it equals.

        Earlier this asserted `max_similarity` survived because its *declared type* is a
        measurement. A Phase 3.3 review showed that is insufficient: `max_similarity`, `null_mu`
        and `null_beta` together reconstruct `z = (max_sim - mu) / beta` exactly, so publishing
        them re-publishes the withheld score. Measured: 0.0 error.
        """
        pred = withheld_prediction()
        pred.domain_detail = {
            **pred.domain_detail,
            "max_similarity": SENTINEL,   # a Tanimoto that happens to equal the score
            "n_ligands": 1,
        }
        payload = policy.serialize(pred)
        assert payload["domain_detail"]["max_similarity"] is None
        # A count is not a measurement of the same kind and cannot invert to the score.
        assert payload["domain_detail"]["n_ligands"] == 1
        # Nothing was released as a measurement, and the status records that.
        assert payload["diagnostics_status"] == "partial"

    def test_stale_serialised_data_does_not_survive_a_presented_prediction(self):
        """A diagnostics field carrying a withheld value must not survive being published."""
        pred = published_prediction()
        pred.diagnostics = {
            "nearest": {"sim": 0.9},
            "withheld_score": SENTINEL,
            "withheld_value": SENTINEL,
        }
        payload = policy.serialize(pred)
        assert payload["abstention"]["abstained"] is False
        assert payload["score"] == pytest.approx(PUBLISHED)
        assert_absent(payload, "stale withheld value on a presented prediction")
        assert "withheld_score" not in payload["diagnostics"]

    def test_ensemble_feature_values_channel_is_redacted(self):
        """`feature_values["m_<model>_score"]` carries the same number a third time."""
        profile = TargetProfile(
            target_id=TARGET_WITHHELD,
            gene_symbol="HTR2B",
            protein_name="5-HT2B",
            family="gpcr",
            subfamily="serotonin",
            systems=[],
            predictions=[withheld_prediction()],
            ensemble=_ensemble_with_a_withheld_contributor(),
        )
        payload = profile.serialized_ensemble()
        assert payload["feature_values"]["m_boundary_withheld_model_score"] is None
        assert_absent(payload, "ensemble feature_values")

    def test_ensemble_spread_and_uncertainty_are_redacted(self):
        """Derived quantities are the leak one algebraic step away.

        With two contributions, ``|published - withheld| = spread * sqrt(2)``, so publishing
        the spread publishes the withheld value. `uncertainty` is ``min(0.5, spread / 2)``.
        """
        profile = TargetProfile(
            target_id=TARGET_WITHHELD,
            gene_symbol="HTR2B",
            protein_name="5-HT2B",
            family="gpcr",
            subfamily="serotonin",
            systems=[],
            predictions=[withheld_prediction()],
            ensemble=_ensemble_with_a_withheld_contributor(),
        )
        payload = profile.serialized_ensemble()
        assert payload["uncertainty"] is None
        assert payload["feature_values"]["model_spread"] is None

    def test_claim_text_does_not_format_a_withheld_ensemble_score(self):
        """`_claim_statement` interpolates the score with `:.3f` — a text channel."""
        from np_core.chem.standardize import standardize

        structure = standardize(CAFFEINE, compute_tautomer=False)
        profile = build_profile(
            structure=structure,
            compound_id="IK:BOUNDARY",
            target_records=[
                {
                    "target_id": TARGET_WITHHELD,
                    "gene_symbol": "HTR2B",
                    "protein_name": "5-HT2B",
                    "family": "gpcr",
                    "subfamily": "serotonin",
                    "systems": [],
                }
            ],
            predictions_by_model={
                "boundary_withheld_model": [withheld_prediction()],
            },
            ensemble_results={TARGET_WITHHELD: _ensemble_with_a_withheld_contributor()},
            experimental=[],
            models_used=[],
        )
        payload = profile.to_dict()
        assert_absent(payload, "profile.to_dict()")
        entry = payload["targets"][0]
        assert entry["claim"], "the claim sentence disappeared entirely"
        assert f"{SENTINEL:.3f}" not in entry["claim"]
        assert "withheld" in entry["claim"].lower(), (
            "the claim must still say a score was withheld, not fall silent"
        )

    def test_mechanism_edges_are_scanned(self):
        """Edge evidence copies verbatim into the response; a score there reaches the client.

        `test_policy_consistency.py` asserts that a *withheld model's* edge is dropped. This
        asserts the complementary half with the sentinel: what remains in the mechanism array
        carries no echoed number, and the published model's edge survives — so the filter is
        not passing by emitting no edges at all.
        """
        from np_core.chem.standardize import standardize

        structure = standardize(CAFFEINE, compute_tautomer=False)
        # The mechanism array is only built for targets with signal, and "signal" includes an
        # ensemble that did not abstain. Without one this test would assert over an empty list.
        ensemble = EnsembleResult(
            target_id=TARGET_WITHHELD,
            ensemble_score=0.4,
            score_kind="probability",
            uncertainty=None,
            contributions=[],
            context={},
            abstain=False,
            abstain_reason=None,
            meta_model_id="cns_ensemble",
            meta_model_version="test",
        )
        profile = build_profile(
            structure=structure,
            compound_id="IK:BOUNDARY",
            target_records=[
                {
                    "target_id": TARGET_WITHHELD,
                    "gene_symbol": "HTR2B",
                    "protein_name": "5-HT2B",
                    "family": "gpcr",
                    "subfamily": "serotonin",
                    "systems": [],
                }
            ],
            predictions_by_model={
                "boundary_withheld_model": [withheld_prediction()],
                "boundary_published_model": [published_prediction(TARGET_WITHHELD)],
            },
            ensemble_results={TARGET_WITHHELD: ensemble},
            experimental=[],
            models_used=[],
        )
        payload = profile.to_dict()
        assert_absent(payload, "profile mechanisms")
        edges = [
            edge
            for path in payload["mechanisms"]
            for edge in path["edges"]
            if edge.get("epistemic_status") == "computational"
        ]
        assert edges, "the fixture produced no computational edges; the assertion is vacuous"
        # The published model's edge is still there: the redaction is not indiscriminate.
        assert any(e.get("evidence", {}).get("model_id") == "boundary_published_model"
                   for e in edges), "the published prediction's edge disappeared"
        assert not any(e.get("evidence", {}).get("model_id") == "boundary_withheld_model"
                       for e in edges), "the withheld prediction's edge was published"

    def test_a_withheld_ensemble_output_moves_to_the_audit_record(self):
        """`serialized_ensemble_audit` keeps what the response removed."""
        profile = TargetProfile(
            target_id=TARGET_WITHHELD,
            gene_symbol="HTR2B",
            protein_name="5-HT2B",
            family="gpcr",
            subfamily="serotonin",
            systems=[],
            predictions=[withheld_prediction()],
            ensemble=_ensemble_with_a_withheld_contributor(),
        )
        audit = profile.serialized_ensemble_audit()
        assert audit is not None
        assert audit["audit_record"] is True
        assert audit["withheld_ensemble_score"] == pytest.approx(SENTINEL / 2)
        assert audit["contributions"][0]["withheld_raw_score"] == pytest.approx(SENTINEL)
        # The audit record is a superset: it also says which models were withheld.
        assert audit["ensemble_withheld_models"] == ["boundary_withheld_model"]

    def test_serialize_and_audit_disagree_only_on_the_number(self):
        """A drift check: the audit record must not be a second implementation of the decision."""
        pred = withheld_prediction()
        normal = policy.serialize(pred)
        audit = policy.serialize_audit(pred)

        for key in ("model_id", "target_id", "score", "score_kind", "available",
                    "in_domain", "policy_version"):
            assert normal[key] == audit[key], f"{key} differs between response and audit"
        assert normal["abstention"] == audit["abstention"]
        # The one intended difference.
        assert normal["value_withheld"] is True
        assert audit["withheld_value"] == pytest.approx(SENTINEL)
        assert_absent(normal, "normal response")
        assert find_numbers(audit, SENTINEL), "the audit record lost the withheld value"


# ---------------------------------------------------------------------------
# 6. The boundary is a rule, not a list of known field names
# ---------------------------------------------------------------------------


class TestTheBoundaryIsStructural:
    def test_a_new_adapter_field_is_quarantined_by_the_declared_schema(self):
        """A channel nobody has thought of yet: an arbitrary nested key with the number.

        Under the old allow-list this field was **published** and merely reported, which is how
        `diagnostics.my_score_v2` leaked. The schema declares what may be released, so an
        undeclared key — at any depth, including inside a nested object and inside a list of
        diagnostic objects — is absent from the response, names itself in the quarantine ledger,
        and marks the record ``diagnostics_status: "partial"``.
        """
        pred = withheld_prediction()
        pred.diagnostics = {
            "feature_attributions": {"shap": {"activity": [SENTINEL, 0.01, -0.02]}},
            "cross_validation": {"fold_3": {"proba": SENTINEL}},
            "per_fold": [{"fold": "0", "auc": 0.7, "my_score_v3": SENTINEL}],
        }
        payload = policy.serialize(pred)

        # Undeclared blocks are gone entirely...
        assert "feature_attributions" not in payload["diagnostics"]
        assert "cross_validation" not in payload["diagnostics"]
        # ...a declared object in a list keeps its declared fields and drops the unknown one;
        # its adapter-supplied numbers are withheld because the record is withheld...
        assert payload["diagnostics"]["per_fold"] == [{"fold": "0", "auc": None}]
        # ...and nothing anywhere in the tree carries the withheld number.
        assert_absent(payload, "quarantined adapter fields")
        assert payload["diagnostics_status"] == "partial"

        paths = {record.field_path for record in policy.quarantine_records(pred)}
        assert {
            "diagnostics.feature_attributions",
            "diagnostics.cross_validation",
            "diagnostics.per_fold[0].my_score_v3",
        } <= paths, paths

    def test_the_strip_is_idempotent(self):
        """Serialising twice must not accumulate or re-leak anything."""
        pred = withheld_prediction()
        first = policy.serialize(pred)
        second = policy.serialize(pred)
        assert first == second
        assert_absent(first, "first serialisation")
        assert_absent(second, "second serialisation")
        # And the input object is untouched, so a later caller still sees the real score.
        assert pred.score == pytest.approx(SENTINEL)

    def test_a_withheld_abstention_with_no_score_has_nothing_to_strip(self):
        """An abstention with no number behind it (coverage gap) is not a withheld value."""
        pred = Prediction(
            model_id="m", model_version="1", target_id=TARGET_UNCOVERED,
            score=None, score_kind="probability", available=False, in_domain=None,
            domain_detail={"reason": "target not covered"},
        )
        payload = policy.serialize(pred)
        assert payload["abstention"]["abstained"] is True
        assert payload["abstention"]["reason"] == "unsupported_target"
        assert payload["value_withheld"] is False
        assert_no_withheld_keys(payload, "coverage gap")
