from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from fractureguard.data.training_data import (
    build_yolo_variant,
    load_frozen_labels,
    verify_yolo_variant,
)
from fractureguard.training import plan_run_action, summarize_results_csv


def _make_source(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a tiny 16-bit source tree in Kaggle's split-archive layout."""
    source = tmp_path / "source"
    rows, labels = [], []
    cases = [
        ("p1_a", "p1", "train", ["0 0.5 0.5 0.2 0.2"]),
        ("p1_b", "p1", "train", []),
        ("p2_a", "p2", "val", ["0 0.3 0.4 0.1 0.1", "0 0.6 0.6 0.2 0.1"]),
    ]
    for index, (image_id, patient, split, boxes) in enumerate(cases):
        folder = source / f"images_part{index + 1}"
        folder.mkdir(parents=True)
        pixels = (np.arange(40 * 30, dtype=np.uint16).reshape(40, 30) * (index + 7)).astype(
            np.uint16
        )
        path = folder / f"{image_id}.png"
        Image.fromarray(pixels).save(path)
        rows.append(
            {
                "image_id": image_id,
                "patient_id": patient,
                "image_path": f"images/{image_id}.png",
                "m2_split": split,
                "fracture_box_count": len(boxes),
                "fracture_visible": bool(boxes),
                "width": 30,
                "height": 40,
                "file_hash_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        labels.append(
            {
                "image_id": image_id,
                "m2_split": split,
                "fracture_box_count": len(boxes),
                "yolo_boxes": "|".join(boxes),
            }
        )
    cohort = tmp_path / "cohort.csv"
    label_csv = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(cohort, index=False)
    pd.DataFrame(labels).to_csv(label_csv, index=False)
    return source, cohort, label_csv


def test_build_and_verify_with_frozen_labels(tmp_path: Path) -> None:
    source, cohort, labels = _make_source(tmp_path)
    out = tmp_path / "derived"
    frame = build_yolo_variant(cohort, source, out, "percentile_1_99", workers=1, labels_csv=labels)
    assert int(frame["box_count"].sum()) == 3
    root = out / "percentile_1_99"
    assert yaml.safe_load((root / "dataset.yaml").read_text())["val"] == "images/val"
    assert (root / "labels" / "train" / "p1_b.txt").read_text() == ""
    report = verify_yolo_variant(root, cohort, labels, workers=1)
    assert report["passed"] is True
    assert report["counts"]["val"] == {"images": 1, "labels": 1, "boxes": 2}
    assert not list(root.rglob("*.tmp"))


def test_hash_mismatch_blocks_dataset_yaml(tmp_path: Path) -> None:
    source, cohort, labels = _make_source(tmp_path)
    frame = pd.read_csv(cohort)
    frame.loc[0, "file_hash_sha256"] = "0" * 64
    frame.to_csv(cohort, index=False)
    out = tmp_path / "derived"
    with pytest.raises(RuntimeError, match="1 of 3 cases failed"):
        build_yolo_variant(cohort, source, out, "full_range", workers=1, labels_csv=labels)
    root = out / "full_range"
    assert not (root / "dataset.yaml").exists()
    failures = pd.read_csv(root / "build_failures.csv")
    assert failures["error"].str.contains("SHA-256").all()


def test_verify_detects_truncated_image_and_extra_files(tmp_path: Path) -> None:
    source, cohort, labels = _make_source(tmp_path)
    out = tmp_path / "derived"
    build_yolo_variant(cohort, source, out, "full_range", workers=1, labels_csv=labels)
    root = out / "full_range"
    image = root / "images" / "train" / "p1_a.png"
    image.write_bytes(image.read_bytes()[:40])
    (root / "images" / "val" / "stray.png").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="verification failed"):
        verify_yolo_variant(root, cohort, labels, workers=1)
    report = yaml.safe_load((root / "verification.json").read_text())
    joined = " ".join(report["problems"])
    assert "failed decoding" in joined and "unexpected images" in joined


def test_verify_detects_label_drift_and_test_split(tmp_path: Path) -> None:
    source, cohort, labels = _make_source(tmp_path)
    out = tmp_path / "derived"
    build_yolo_variant(cohort, source, out, "full_range", workers=1, labels_csv=labels)
    root = out / "full_range"
    (root / "labels" / "val" / "p2_a.txt").write_text("0 0.3 0.4 0.1 0.1\n0 0.6 0.6 0.2 0.11\n")
    (root / "images" / "test").mkdir()
    with pytest.raises(RuntimeError):
        verify_yolo_variant(root, cohort, labels, workers=1, decode_images=False)
    problems = " ".join(yaml.safe_load((root / "verification.json").read_text())["problems"])
    assert "differs from frozen labels" in problems and "'test'" in problems


def test_frozen_labels_reject_bad_rows(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    pd.DataFrame(
        [{"image_id": "a", "fracture_box_count": 2, "yolo_boxes": "0 0.5 0.5 0.1 0.1"}]
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="count mismatch"):
        load_frozen_labels(path)
    pd.DataFrame(
        [{"image_id": "a", "fracture_box_count": 1, "yolo_boxes": "0 0.98 0.5 0.1 0.1"}]
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="leaves the image"):
        load_frozen_labels(path)


def test_plan_run_action(tmp_path: Path) -> None:
    run = tmp_path / "run"
    card = tmp_path / "card.yaml"
    assert plan_run_action(run, card) == "train"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "last.pt").write_bytes(b"")
    assert plan_run_action(run, card) == "resume"
    (run / "weights" / "best.pt").write_bytes(b"")
    card.write_text(yaml.safe_dump({"status": "running"}))
    assert plan_run_action(run, card) == "resume"
    card.write_text(yaml.safe_dump({"status": "completed"}))
    assert plan_run_action(run, card) == "skip"


def test_summarize_results_csv_picks_best_epoch(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    pd.DataFrame(
        {
            "                  epoch": [1, 2, 3],
            "metrics/mAP50(B)": [0.1, 0.4, 0.3],
            "metrics/mAP50-95(B)": [0.05, 0.2, 0.15],
        }
    ).to_csv(path, index=False)
    summary = summarize_results_csv(path)
    assert summary["epochs_completed"] == 3
    assert summary["best_epoch"] == 2
    assert summary["best_metrics"]["mAP50-95"] == pytest.approx(0.2)
    assert summarize_results_csv(tmp_path / "missing.csv")["epochs_completed"] == 0


def test_kaggle_bundle_has_checksummed_manifests_and_no_test_split(tmp_path: Path) -> None:
    import importlib.util
    import json
    import zipfile

    script = Path(__file__).resolve().parents[1] / "scripts" / "build_kaggle_bundle.py"
    spec = importlib.util.spec_from_file_location("build_kaggle_bundle", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    root = tmp_path / "proj"
    (root / "src" / "fractureguard").mkdir(parents=True)
    (root / "src" / "fractureguard" / "__init__.py").write_text("")
    (root / "data" / "manifests").mkdir(parents=True)
    (root / "data" / "manifests" / "grazpedwri_m2_cohort.csv").write_text("image_id\n")
    (root / "data" / "manifests" / "grazpedwri_ready_manifest.csv").write_text("test rows\n")
    output = tmp_path / "bundle.zip"
    labels = root / "data" / "manifests" / "grazpedwri_m2_labels.csv"
    with pytest.raises(FileNotFoundError, match=labels.name):
        module.build_bundle(root, output)
    assert not output.exists()
    labels.write_text("image_id,yolo_text\n")
    manifest = module.build_bundle(root, output)
    names = set(zipfile.ZipFile(output).namelist())
    assert "data/manifests/grazpedwri_m2_cohort.csv" in names
    assert "data/manifests/grazpedwri_m2_labels.csv" in names
    assert "data/manifests/grazpedwri_ready_manifest.csv" not in names
    stored = json.loads(zipfile.ZipFile(output).read("BUNDLE_MANIFEST.json"))
    assert stored["files"] == manifest["files"]
