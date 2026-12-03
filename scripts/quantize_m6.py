"""Create the static INT8 candidate using the frozen training partition only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import onnx
import onnxruntime as ort
import pandas as pd
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from run_m6_fp32 import SEED, SIZE, prepare
from ultralytics.data.augment import LetterBox

from fractureguard.data.training_data import _resolve_source_image


def calibration_images(cohort_path: Path, test_path: Path) -> pd.DataFrame:
    cohort = pd.read_csv(cohort_path)
    held_out = pd.read_csv(test_path)
    train_rows = cohort["m2_split"].eq("train") & cohort["split"].eq("train")
    training = cohort.loc[train_rows].sort_values("image_id")
    excluded = pd.concat([cohort.loc[~train_rows], held_out], ignore_index=True)
    for column in ("patient_id", "study_id", "image_id", "file_hash_sha256"):
        if training[column].isna().any() or set(training[column]) & set(excluded[column]):
            raise ValueError(f"Training rows overlap held-out data or lack {column}")
    unique_patients = training.sample(frac=1, random_state=SEED).drop_duplicates("patient_id")
    selected = unique_patients.groupby(["projection", "fracture_visible"]).sample(
        n=32, random_state=SEED
    )
    if len(selected) != 128 or not selected["projection"].isin({"frontal", "lateral"}).all():
        raise ValueError("Expected 128 training images stratified by view and fracture label")
    return selected.sort_values("image_id")


class CalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, images: list[Path]) -> None:
        self.input_name = input_name
        self.images = images
        self.letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=True, stride=32)
        self.rewind()

    def rewind(self) -> None:
        self.pending = iter(self.images)
        self.read_count = 0

    def get_next(self) -> dict | None:
        path = next(self.pending, None)
        if path is None:
            return None
        tensor, _ = prepare(path, self.letterbox)
        self.read_count += 1
        if self.read_count % 32 == 0:
            print(f"Calibrated {self.read_count}/{len(self.images)} training images", flush=True)
        return {self.input_name: tensor}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/grazpedwri-dx"))
    parser.add_argument(
        "--cohort", type=Path, default=Path("data/manifests/grazpedwri_m2_cohort.csv")
    )
    parser.add_argument(
        "--test", type=Path, default=Path("data/manifests/grazpedwri_m5_test_cohort.csv")
    )
    parser.add_argument("--fp32", type=Path, default=Path("reports/models/m6/yolo26n_fp32.onnx"))
    parser.add_argument("--output", type=Path, default=Path("reports/models/m6/yolo26n_int8.onnx"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/predictions/m6/m6_int8_calibration.json")
    )
    args = parser.parse_args()
    if args.output.resolve() == args.fp32.resolve():
        parser.error("--output must differ from --fp32")
    cv2.setNumThreads(1)
    images = calibration_images(args.cohort, args.test)
    paths = [_resolve_source_image(args.dataset_root, path) for path in images["image_path"]]
    fp32 = onnx.load(args.fp32)
    reader = CalibrationReader(fp32.graph.input[0].name, paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        prepared = Path(temporary) / "fp32_shapes.onnx"
        candidate = Path(temporary) / "int8.onnx"
        quant_pre_process(args.fp32, prepared, skip_optimization=True, skip_symbolic_shape=True)
        quantize_static(
            prepared,
            candidate,
            reader,
            quant_format=QuantFormat.QDQ,
            calibrate_method=CalibrationMethod.MinMax,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv"],
            calibration_providers=["CPUExecutionProvider"],
        )
        onnx.checker.check_model(str(candidate))
        graph = onnx.load(candidate).graph
        quantized = sum(node.op_type == "QuantizeLinear" for node in graph.node)
        signed_weights = sum(
            value.data_type == onnx.TensorProto.INT8 and len(value.dims) == 4
            for value in graph.initializer
        )
        if reader.read_count != len(images) or not quantized or not signed_weights:
            raise ValueError("INT8 graph or calibration input count failed verification")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
        for path in (paths[0], paths[-1]):
            tensor, _ = prepare(path, reader.letterbox)
            output = session.run(None, {reader.input_name: tensor})[0]
            if output.ndim != 3 or output.shape[:2] != (1, 5):
                raise ValueError(f"Unexpected INT8 graph output shape: {output.shape}")
        del session
        os.replace(candidate, args.output)

    report = {
        "method": "static MinMax, S8S8 QDQ, per-channel Conv weights",
        "runtime": ort.__version__,
        "seed": SEED,
        "split": "train",
        "images": len(images),
        "patients": int(images["patient_id"].nunique()),
        "image_ids": images["image_id"].tolist(),
        "quantize_linear_nodes": quantized,
        "signed_int8_conv_weights": signed_weights,
        "fp32_sha256": hashlib.sha256(args.fp32.read_bytes()).hexdigest(),
        "int8_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest(),
        "int8_bytes": args.output.stat().st_size,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {args.output} ({signed_weights} INT8 convolution weights)", flush=True)


if __name__ == "__main__":
    main()
