from __future__ import annotations

import pandas as pd

from fractureguard.data.visual_audit import stratified_overlay_sample


def test_stratified_overlay_sample_is_deterministic_and_exact() -> None:
    frame = pd.DataFrame(
        {
            "image_id": [f"image-{index:03d}" for index in range(120)],
            "split": ["train", "validation", "test"] * 40,
            "projection": ["frontal", "lateral"] * 60,
            "fracture_visible": [True, False, False, True] * 30,
        }
    )
    first = stratified_overlay_sample(frame, count=100, seed=42)
    second = stratified_overlay_sample(frame, count=100, seed=42)

    assert len(first) == 100
    assert first["image_id"].is_unique
    assert first["image_id"].tolist() == second["image_id"].tolist()
