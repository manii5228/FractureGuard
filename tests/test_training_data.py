from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fractureguard.data.training_data import (
    _fracture_only_yolo,
    _normalize_image,
    create_milestone2_cohort,
)


def test_fracture_only_yolo_filters_and_relabels(tmp_path: Path) -> None:
    label = tmp_path / "case.txt"
    label.write_text("3 0.5 0.5 0.2 0.2\n8 0.1 0.1 0.1 0.1\n", encoding="utf-8")
    text, count = _fracture_only_yolo(label)
    assert count == 1
    assert text == "0 0.50000000 0.50000000 0.20000000 0.20000000\n"


def test_normalize_image_produces_8_bit_range(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    pixels = np.arange(256, dtype=np.uint16).reshape(16, 16) * 100
    Image.fromarray(pixels).save(path)
    normalized = _normalize_image(path, "percentile_1_99")
    assert normalized.dtype == np.uint8
    assert normalized.min() == 0
    assert normalized.max() == 255


def test_milestone2_cohort_protects_test_and_cleans_validation(tmp_path: Path) -> None:
    source = tmp_path / "ready.csv"
    output = tmp_path / "cohort.csv"
    frame = pd.DataFrame(
        {
            "image_id": ["train", "val-clean", "val-cast", "test"],
            "patient_id": ["p1", "p2", "p3", "p4"],
            "split": ["train", "validation", "validation", "test"],
            "initial_exam": [True, True, True, True],
            "diagnosis_uncertain": [False, False, False, False],
            "cast": [False, False, True, False],
            "metal": [False, False, False, False],
            "projection": ["frontal", "lateral", "frontal", "frontal"],
            "fracture_visible": [True, False, True, True],
            "fracture_box_count": [1, 0, 1, 1],
        }
    )
    frame.to_csv(source, index=False)
    selected = create_milestone2_cohort(source, output)
    assert selected["image_id"].tolist() == ["train", "val-clean"]
    assert set(selected["m2_split"]) == {"train", "val"}
