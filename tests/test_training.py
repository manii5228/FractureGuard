from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fractureguard.training import load_experiment_spec, validate_dataset_yaml


def test_validate_dataset_yaml_requires_existing_train_and_val(tmp_path: Path) -> None:
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "images" / "val").mkdir()
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "fracture"},
            }
        ),
        encoding="utf-8",
    )
    assert validate_dataset_yaml(dataset)["val"] == "images/val"


def test_validate_dataset_yaml_rejects_test_split(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        yaml.safe_dump({"train": "train", "val": "val", "test": "test"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must not contain a test split"):
        validate_dataset_yaml(dataset)


def test_load_experiment_spec_requires_core_keys(tmp_path: Path) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"model": "yolo26n.pt"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_experiment_spec(spec)
