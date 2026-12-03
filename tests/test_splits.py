from __future__ import annotations

import pandas as pd
import pytest

from fractureguard.data.splits import create_patient_splits


def test_patient_split_is_deterministic_and_has_no_overlap() -> None:
    manifest = pd.DataFrame(
        {
            "patient_id": [f"p{index:03d}" for index in range(40) for _ in range(2)],
            "image_id": [f"i{index:03d}" for index in range(80)],
            "fracture_visible": [index % 4 == 0 for index in range(80)],
        }
    )
    patients_a, images_a = create_patient_splits(manifest, seed=42)
    patients_b, _ = create_patient_splits(manifest, seed=42)

    pd.testing.assert_frame_equal(patients_a, patients_b)
    assert patients_a["patient_id"].nunique() == 40
    assert images_a.groupby("patient_id")["split"].nunique().max() == 1
    assert set(patients_a["split"]) == {"train", "validation", "test"}


def test_patient_split_requires_complete_patient_ids() -> None:
    manifest = pd.DataFrame({"patient_id": ["p1", pd.NA], "fracture_visible": [True, False]})
    with pytest.raises(ValueError, match="patient ID"):
        create_patient_splits(manifest)
