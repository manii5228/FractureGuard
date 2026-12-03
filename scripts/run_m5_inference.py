"""Run the frozen YOLO checkpoint on the M5 test cohort and export fracture boxes only.

Use this on Kaggle with the exact selected ``best.pt`` checkpoint, the M5 bundle, and the
GRAZPEDWRI-DX image dataset attached. It neither reads validation predictions nor calibrates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fractureguard.data.training_data import _normalize_image, _resolve_source_image


def run_inference(
    checkpoint: Path,
    dataset_root: Path,
    cohort_path: Path,
    output: Path,
    *,
    device: str,
    confidence: float,
) -> pd.DataFrame:
    """Export one row per predicted fracture box; zero-detection images are retained downstream."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    cohort = pd.read_csv(cohort_path)
    if "m5_split" not in cohort.columns or not cohort["m5_split"].eq("test").all():
        raise ValueError("Inference cohort must be the frozen M5 test-only cohort")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("M5 inference requires Ultralytics on the GPU host") from error

    model = YOLO(str(checkpoint))
    records: list[dict[str, float | str]] = []
    for row in cohort.itertuples(index=False):
        raw_path = _resolve_source_image(dataset_root, str(row.image_path))
        normalized = _normalize_image(raw_path, "percentile_1_99")
        image = np.repeat(normalized[..., None], 3, axis=2)
        prediction = model.predict(
            source=image,
            imgsz=640,
            conf=confidence,
            device=device,
            verbose=False,
        )[0]
        if prediction.boxes is None:
            continue
        for score in prediction.boxes.conf.detach().cpu().tolist():
            records.append({"image_id": str(row.image_id), "confidence": float(score)})
    boxes = pd.DataFrame(records, columns=["image_id", "confidence"])
    output.parent.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(output, index=False)
    return boxes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.05)
    args = parser.parse_args()
    boxes = run_inference(
        args.checkpoint,
        args.dataset_root,
        args.cohort,
        args.output,
        device=args.device,
        confidence=args.confidence,
    )
    print({"predicted_boxes": len(boxes), "output": str(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
