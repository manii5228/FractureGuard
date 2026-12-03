from __future__ import annotations

import pandas as pd
import pytest

from fractureguard.fusion import (
    aggregate_study_predictions,
    build_view_prediction_table,
    compare_fusion_methods,
    summarize_study_predictions,
)


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["a-front", "a-lat", "b-front", "b-lat", "c-front", "d-front", "d-lat"],
            "patient_id": ["p1", "p1", "p2", "p2", "p3", "p4", "p4"],
            "study_id": ["s1", "s1", "s2", "s2", "s3", "s4", "s4"],
            "m2_split": ["train", "train", "val", "val", "val", "val", "val"],
            "projection": [
                "frontal",
                "lateral",
                "frontal",
                "lateral",
                "frontal",
                "frontal",
                "lateral",
            ],
            "fracture_visible": [True, True, False, False, True, True, True],
        }
    )


def _detections() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ["a-front", "a-lat", "a-lat", "b-front", "c-front", "d-front", "d-lat"],
            "confidence": [0.2, 0.7, 0.8, 0.1, 0.6, 0.45, 0.45],
        }
    )


def test_build_view_table_keeps_detector_misses_and_groups_boxes() -> None:
    views = build_view_prediction_table(_manifest(), _detections())
    b_lateral = views.loc[views["image_id"] == "b-lat"].iloc[0]
    a_lateral = views.loc[views["image_id"] == "a-lat"].iloc[0]
    assert b_lateral["view_score"] == 0.0
    assert b_lateral["detected_box_count"] == 0
    assert a_lateral["view_score"] == 0.8
    assert a_lateral["detected_box_count"] == 2


def test_fusion_builds_study_scores_and_rule_uses_agreement() -> None:
    studies = aggregate_study_predictions(build_view_prediction_table(_manifest(), _detections()))
    s1 = studies.loc[studies["study_id"] == "s1"].iloc[0]
    s3 = studies.loc[studies["study_id"] == "s3"].iloc[0]
    s4 = studies.loc[studies["study_id"] == "s4"].iloc[0]
    assert s1["fused_max_score"] == 0.8
    assert s1["fused_mean_score"] == pytest.approx(0.5)
    assert s3["rule_reason"] == "single_view"
    assert s4["rule_reason"] == "cross_view_agreement"
    assert s4["fused_rule_score"] == pytest.approx(0.5175)
    assert summarize_study_predictions(studies)["paired_studies"] == 3


def test_comparison_reports_single_view_and_fused_metrics() -> None:
    studies = aggregate_study_predictions(build_view_prediction_table(_manifest(), _detections()))
    comparison = compare_fusion_methods(studies, threshold=0.5).set_index("method")
    assert set(comparison.index) == {
        "frontal_only",
        "lateral_only",
        "maximum",
        "mean",
        "rule_based",
    }
    assert comparison.loc["frontal_only", "studies"] == 4
    assert comparison.loc["maximum", "studies"] == 4
    assert comparison.loc["rule_based", "frontal_misses_rescued"] == 2


def test_fusion_rejects_test_rows_and_unknown_predictions() -> None:
    test_manifest = _manifest()
    test_manifest.loc[0, "m2_split"] = "test"
    with pytest.raises(ValueError, match="test rows"):
        build_view_prediction_table(test_manifest, _detections())
    source_test_manifest = _manifest()
    source_test_manifest["split"] = "validation"
    source_test_manifest.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="test rows"):
        build_view_prediction_table(source_test_manifest, _detections())
    unknown = _detections()
    unknown.loc[len(unknown)] = ["not-in-manifest", 0.5]
    with pytest.raises(ValueError, match="absent from manifest"):
        build_view_prediction_table(_manifest(), unknown)
