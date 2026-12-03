"""Run fixed artificial degradations through the frozen M5 detector on Kaggle.

Each condition writes one detector-box CSV. The M4 calibration and triage thresholds are
never read or changed by this script.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from fractureguard.data.training_data import _normalize_image, _resolve_source_image

CONDITIONS = ("downsample_50", "low_contrast_50", "gaussian_noise_sd10")


def degrade(image: np.ndarray, condition: str, *, image_id: str, seed: int) -> np.ndarray:
    """Apply one deterministic degradation to a percentile-normalized uint8 image."""
    source = Image.fromarray(image, mode="L")
    if condition == "downsample_50":
        width, height = source.size
        reduced = source.resize(
            (max(1, width // 2), max(1, height // 2)), resample=Image.Resampling.BILINEAR
        )
        return np.asarray(reduced.resize(source.size, resample=Image.Resampling.BILINEAR))
    if condition == "low_contrast_50":
        return np.asarray(ImageEnhance.Contrast(source).enhance(0.5))
    if condition == "gaussian_noise_sd10":
        image_seed = seed + zlib.crc32(image_id.encode("utf-8"))
        random = np.random.default_rng(image_seed)
        noise = random.normal(0.0, 10.0, size=image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown degradation: {condition}")


def run_degradation_inference(
    checkpoint: Path,
    dataset_root: Path,
    cohort_path: Path,
    output_dir: Path,
    *,
    device: str,
    confidence: float,
    seed: int,
    batch_size: int = 32,
) -> dict[str, int]:
    """Write one row per predicted fracture box for each fixed degradation condition."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    cohort = pd.read_csv(cohort_path)
    if "m5_split" not in cohort.columns or not cohort["m5_split"].eq("test").all():
        raise ValueError("Degradation cohort must be the frozen M5 test-only cohort")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Degradation inference requires Ultralytics on the GPU host") from error

    model = YOLO(str(checkpoint))
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for condition in CONDITIONS:
        records: list[dict[str, float | str]] = []
        for start in range(0, len(cohort), batch_size):
            image_ids: list[str] = []
            images: list[np.ndarray] = []
            for row in cohort.iloc[start : start + batch_size].itertuples(index=False):
                image_id = str(row.image_id)
                raw_path = _resolve_source_image(dataset_root, str(row.image_path))
                normalized = _normalize_image(raw_path, "percentile_1_99")
                changed = degrade(normalized, condition, image_id=image_id, seed=seed)
                image_ids.append(image_id)
                images.append(np.repeat(changed[..., None], 3, axis=2))
            predictions = model.predict(
                source=images,
                imgsz=640,
                conf=confidence,
                device=device,
                batch=batch_size,
                verbose=False,
            )
            for image_id, prediction in zip(image_ids, predictions, strict=True):
                if prediction.boxes is None:
                    continue
                for score in prediction.boxes.conf.detach().cpu().tolist():
                    records.append({"image_id": image_id, "confidence": float(score)})
        boxes = pd.DataFrame(records, columns=["image_id", "confidence"])
        boxes.to_csv(output_dir / f"m5_detector_boxes_{condition}.csv", index=False)
        counts[condition] = len(boxes)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    counts = run_degradation_inference(
        args.checkpoint,
        args.dataset_root,
        args.cohort,
        args.output_dir,
        device=args.device,
        confidence=args.confidence,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print({"conditions": counts, "output_dir": str(args.output_dir)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
