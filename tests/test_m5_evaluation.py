from __future__ import annotations

import pandas as pd
import pytest

from fractureguard.evaluation import (
    assess_fracatlas_external_test,
    build_m5_challenge_table,
    build_m5_error_case_table,
    build_m5_study_predictions,
    build_m5_subgroup_table,
    build_m5_test_cohort,
    build_m5_view_prediction_table,
    summarize_m5_cohort,
)


def _manifest() -> pd.DataFrame:
    return pd.DataFrame({
        "image_id": ["a", "b", "c"], "patient_id": ["p1", "p1", "p2"],
        "study_id": ["s1", "s1", "s2"], "split": ["test", "test", "validation"],
        "projection": ["frontal", "lateral", "frontal"], "initial_exam": [True, True, True],
        "diagnosis_uncertain": [False, False, False], "cast": [False, False, False],
        "metal": [False, False, False], "fracture_visible": [True, True, False],
    })


def test_m5_cohort_is_clean_and_test_only() -> None:
    cohort = build_m5_test_cohort(_manifest())
    assert summarize_m5_cohort(cohort) == {
        "images": 2,
        "patients": 1,
        "studies": 1,
        "positive_images": 2,
        "positive_studies": 1,
    }
    detections = pd.DataFrame({"image_id": ["a"], "confidence": [0.9]})
    views = build_m5_view_prediction_table(cohort, detections)
    assert set(views["fusion_split"]) == {"test"}
    studies = build_m5_study_predictions(views)
    assert set(studies["fusion_split"]) == {"test"}


def test_m5_rejects_non_test_inputs() -> None:
    with pytest.raises(ValueError, match="test-only"):
        build_m5_view_prediction_table(
            _manifest(), pd.DataFrame({"image_id": ["a"], "confidence": [0.9]})
        )


def _triaged_studies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study_id": ["s1", "s2"],
            "patient_id": ["p1", "p2"],
            "study_fracture_visible": [True, False],
            "triage_decision": ["no_fracture_detected", "suspected_fracture"],
            "calibrated_probability": [0.02, 0.99],
            "fused_max_score": [0.1, 0.9],
            "frontal_available": [True, True],
            "lateral_available": [True, False],
            "frontal_score": [0.1, 0.9],
            "lateral_score": [0.05, None],
            "frontal_box_count": [0, 2],
            "lateral_box_count": [0, 0],
        }
    )


def _metadata_cohort() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study_id": ["s1", "s1", "s2"],
            "patient_id": ["p1", "p1", "p2"],
            "age": [10, 10, 16],
            "sex": ["F", "F", "M"],
            "device_manufacturer": ["Siemens", "Siemens", "Agfa"],
            "fracture_box_count": [1, 1, 0],
            "width": [1200, 1200, 800],
            "height": [1000, 1000, 700],
        }
    )


def test_m5_secondary_analysis_keeps_errors_and_small_group_guard() -> None:
    studies = _triaged_studies()
    cohort = _metadata_cohort()
    subgroups = build_m5_subgroup_table(studies, cohort)
    assert not subgroups["eligible_for_comparative_claim"].any()
    challenges = build_m5_challenge_table(studies, cohort)
    assert "single_view" in set(challenges["value"])
    errors = build_m5_error_case_table(studies, cohort)
    assert set(errors["case_category"]) == {
        "accepted_false_negative",
        "accepted_false_positive",
    }


def test_fracatlas_gate_refuses_unlabelled_hand_images() -> None:
    manifest = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "anatomy_group": ["hand", "hand"],
            "fracture_visible": [True, False],
            "wrist_compatible": [None, None],
            "is_duplicate_copy": [False, False],
        }
    )
    report = assess_fracatlas_external_test(manifest)
    assert report["status"] == "blocked_manual_anatomy_review"
    assert report["eligible_unique_wrist_images"] == 0
