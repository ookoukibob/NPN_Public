"""Keep the served calibration warning consistent with its benchmark artifact."""

import json
from pathlib import Path

from np_core.models.boosted import BoostedTargetClassifier


def test_served_overconfident_target_count_matches_calibration_analysis():
    repo_root = Path(__file__).resolve().parents[3]
    analysis_path = repo_root / "data" / "benchmarks" / "calibration_analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    per_target = analysis["per_target"]
    overconfident = sum(
        float(record["calibration_slope"]) < 0.8
        for record in per_target.values()
    )
    total = len(per_target)

    report = BoostedTargetClassifier(models={}).calibration_report()
    expected = f"calibration_slope` < 0.8 for {overconfident} of {total} targets"
    assert expected in report["note"]
    assert (overconfident, total) == (31, 40)
