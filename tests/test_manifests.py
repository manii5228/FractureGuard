from __future__ import annotations

import pandas as pd

from fractureguard.data.manifests import (
    _flag,
    _fracatlas_anatomy_group,
    _fracatlas_projection,
    join_graz_image_audit,
    merge_dataset_manifests,
    summarize_dataset_manifest,
)


def test_flag_handles_blank_and_positive_values() -> None:
    assert not _flag("")
    assert not _flag(float("nan"))
    assert _flag(1)
    assert _flag(1.0)
    assert _flag("yes")


def test_fracatlas_anatomy_and_projection_labels() -> None:
    row = pd.Series(
        {
            "hand": 1,
            "leg": 0,
            "hip": 0,
            "shoulder": 0,
            "mixed": 0,
            "frontal": 1,
            "lateral": 1,
            "oblique": 0,
        }
    )
    assert _fracatlas_anatomy_group(row) == "hand"
    assert _fracatlas_projection(row) == "frontal+lateral"


def test_manifest_summary_reports_duplicates() -> None:
    frame = pd.DataFrame(
        {
            "fracture_visible": [True, False, True],
            "patient_id": [pd.NA, pd.NA, pd.NA],
            "study_id": [pd.NA, pd.NA, pd.NA],
            "is_duplicate_copy": [False, False, True],
            "anatomy_group": ["hand", "leg", "hand"],
        }
    )
    summary = summarize_dataset_manifest(frame)
    assert summary["fracture_positive"] == 2
    assert summary["duplicate_copies_to_exclude"] == 1
    assert summary["anatomy_groups"] == {"hand": 2, "leg": 1}


def test_merge_dataset_manifests_rejects_overlapping_ids(tmp_path) -> None:
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    output = tmp_path / "merged.csv"
    pd.DataFrame({"image_id": ["same"]}).to_csv(first, index=False)
    pd.DataFrame({"image_id": ["same"]}).to_csv(second, index=False)

    try:
        merge_dataset_manifests([first, second], output)
    except ValueError as error:
        assert "duplicate image IDs" in str(error)
    else:
        raise AssertionError("Expected duplicate IDs to be rejected")


def test_join_graz_image_audit_flags_cross_split_duplicates(tmp_path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    audit_path = tmp_path / "audit.csv"
    output_path = tmp_path / "ready.csv"
    pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "split": ["train", "test"],
            "image_available": [False, False],
        }
    ).to_csv(manifest_path, index=False)
    pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "image_path": ["a.png", "b.png"],
            "width": [100, 100],
            "height": [100, 100],
            "image_mode": ["L", "L"],
            "source_bit_depth": [8, 8],
            "file_size_bytes": [10, 10],
            "file_hash_sha256": ["same", "same"],
            "read_error": [pd.NA, pd.NA],
        }
    ).to_csv(audit_path, index=False)

    frame = join_graz_image_audit(manifest_path, audit_path, output_path)

    assert frame["duplicate_crosses_split"].all()
    assert frame["is_duplicate_copy"].sum() == 1
