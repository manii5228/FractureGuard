from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fractureguard.calibration import (
    apply_triage_policy,
    calibration_metrics,
    choose_abstention_thresholds,
    fit_validation_platt_calibrator,
    reliability_table,
    selective_risk_coverage,
)


def _validation_studies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study_id": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "m2_split": ["val"] * 6,
            "study_fracture_visible": [False, False, False, True, True, True],
            "fused_max_score": [0.05, 0.12, 0.22, 0.76, 0.88, 0.97],
        }
    )


def test_validation_platt_calibration_is_monotonic_and_serialisable() -> None:
    studies = _validation_studies()
    calibrator = fit_validation_platt_calibrator(studies)
    probabilities = calibrator.predict(studies["fused_max_score"])
    assert np.all(np.diff(probabilities) > 0)
    assert calibrator.to_dict()["method"] == "platt_logistic"
    metrics = calibration_metrics(studies["study_fracture_visible"], probabilities, bins=3)
    assert metrics["studies"] == 6
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert len(reliability_table(studies["study_fracture_visible"], probabilities, bins=3)) == 3
    numeric_labels = reliability_table(np.array([0.0, 1.0]), np.array([0.1, 0.9]), bins=2)
    assert numeric_labels["observed_frequency"].tolist() == [0.0, 1.0]


def test_calibration_rejects_non_validation_or_test_rows() -> None:
    train_mixed = _validation_studies()
    train_mixed.loc[0, "m2_split"] = "train"
    with pytest.raises(ValueError, match="validation-only"):
        fit_validation_platt_calibrator(train_mixed)
    test_mixed = _validation_studies()
    test_mixed.loc[0, "m2_split"] = "test"
    with pytest.raises(ValueError, match="test rows"):
        fit_validation_platt_calibrator(test_mixed)


def test_abstention_policy_assigns_three_distinct_outputs() -> None:
    probabilities = np.array([0.01, 0.10, 0.45, 0.55, 0.92, 0.99])
    labels = np.array([False, False, False, True, True, True])
    policy = choose_abstention_thresholds(
        probabilities,
        labels,
        maximum_negative_risk=0.0,
        minimum_positive_precision=1.0,
    )
    assert policy["negative_threshold"] < policy["positive_threshold"]
    assigned = apply_triage_policy(
        _validation_studies(),
        probabilities,
        negative_threshold=float(policy["negative_threshold"]),
        positive_threshold=float(policy["positive_threshold"]),
    )
    assert set(assigned["triage_decision"]) == {
        "no_fracture_detected",
        "uncertain_manual_review",
        "suspected_fracture",
    }
    curve = selective_risk_coverage(probabilities, labels, points=3)
    assert curve.iloc[-1]["coverage"] == pytest.approx(1.0)
