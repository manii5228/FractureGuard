"""Export and benchmark the frozen fracture detector using validation radiographs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import psutil
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from fractureguard.calibration.study import apply_triage_policy
from fractureguard.data.training_data import _normalize_image, _resolve_source_image
from fractureguard.evaluation.m5 import _load_policy

SIZE = 640
CONFIDENCE = 0.05
NMS_IOU = 0.5
BOX_ATOL = 0.1
SCORE_ATOL = 0.0005
SEED = 42
WARMUPS = 20
REPETITIONS = 200
Backend = Callable[[np.ndarray], np.ndarray]


def export_checkpoint(checkpoint: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        copy = Path(temporary) / checkpoint.name
        shutil.copy2(checkpoint, copy)
        exported = Path(
            YOLO(str(copy)).export(
                format="onnx",
                imgsz=SIZE,
                batch=1,
                quantize=32,
                device="cpu",
                dynamic=True,
                simplify=False,
                nms=None,
                opset=18,
            )
        )
        onnx.checker.check_model(str(exported))
        os.replace(exported, destination)


def validation_pairs(cohort_path: Path, dataset_root: Path) -> list[tuple[Path, Path]]:
    cohort = pd.read_csv(cohort_path)
    validation = cohort.loc[cohort["m2_split"].eq("val")]
    pairs: list[tuple[str, bool, Path, Path]] = []
    for study_id, views in validation.groupby("study_id"):
        frontal = views.loc[views["projection"].eq("frontal")].sort_values("image_id")
        lateral = views.loc[views["projection"].eq("lateral")].sort_values("image_id")
        if len(frontal) == len(lateral) == 1:
            pairs.append(
                (
                    str(study_id),
                    bool(views["fracture_visible"].any()),
                    Path(frontal.iloc[0]["image_path"]),
                    Path(lateral.iloc[0]["image_path"]),
                )
            )
    pairs_table = pd.DataFrame(pairs, columns=["study", "fracture", "frontal", "lateral"])
    selected = pairs_table.groupby("fracture").sample(n=6, random_state=SEED)
    if len(selected) != 12:
        raise ValueError("Expected six positive and six negative paired validation studies")
    return [
        (
            _resolve_source_image(dataset_root, frontal.as_posix()),
            _resolve_source_image(dataset_root, lateral.as_posix()),
        )
        for frontal, lateral in selected[["frontal", "lateral"]].itertuples(index=False, name=None)
    ]


def prepare(path: Path, letterbox: LetterBox) -> tuple[np.ndarray, tuple[int, int]]:
    pixels = _normalize_image(path, "percentile_1_99")
    image = letterbox(image=cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB))
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, pixels.shape


def detections(
    raw: np.ndarray,
    input_shape: tuple[int, ...],
    original_shape: tuple[int, int],
    *,
    confidence: float = CONFIDENCE,
) -> np.ndarray:
    if raw.ndim != 3 or raw.shape[:2] != (1, 5) or raw.dtype != np.float32:
        raise ValueError(
            f"Expected a single-class raw YOLO FP32 output, got {raw.shape} {raw.dtype}"
        )
    boxes = non_max_suppression(torch.from_numpy(raw), confidence, NMS_IOU)[0]
    scale_boxes(input_shape[-2:], boxes[:, :4], original_shape)
    return boxes.numpy()


def check_parity(
    pairs: list[tuple[Path, Path]],
    letterbox: LetterBox,
    pytorch: Backend,
    onnx_cpu: Backend,
    m5_reference: YOLO,
) -> dict:
    box_error, score_error, count = 0.0, 0.0, 0
    shapes = set()
    for pair in pairs:
        for path in pair:
            tensor, original = prepare(path, letterbox)
            shapes.add(tensor.shape[-2:])
            expected = detections(pytorch(tensor), tensor.shape, original)
            actual = detections(onnx_cpu(tensor), tensor.shape, original)
            pixels = _normalize_image(path, "percentile_1_99")
            original_pipeline = (
                m5_reference.predict(
                    source=cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB),
                    imgsz=SIZE,
                    conf=CONFIDENCE,
                    device="cpu",
                    verbose=False,
                )[0]
                .boxes.data.cpu()
                .numpy()
            )
            np.testing.assert_array_equal(
                expected[:, 5], original_pipeline[:, 5], err_msg=path.name
            )
            np.testing.assert_allclose(
                expected[:, :4], original_pipeline[:, :4], rtol=0, atol=BOX_ATOL, err_msg=path.name
            )
            np.testing.assert_allclose(
                expected[:, 4], original_pipeline[:, 4], rtol=0, atol=SCORE_ATOL, err_msg=path.name
            )
            np.testing.assert_array_equal(actual[:, 5], expected[:, 5], err_msg=path.name)
            np.testing.assert_allclose(
                actual[:, :4], expected[:, :4], rtol=0, atol=BOX_ATOL, err_msg=path.name
            )
            np.testing.assert_allclose(
                actual[:, 4], expected[:, 4], rtol=0, atol=SCORE_ATOL, err_msg=path.name
            )
            absolute_error = np.abs(expected[:, :5] - actual[:, :5])
            box_error = max(box_error, float(absolute_error[:, :4].max(initial=0)))
            score_error = max(score_error, float(absolute_error[:, 4].max(initial=0)))
            count += len(actual)
    if count == 0 or len(shapes) < 2:
        raise ValueError("Parity requires detections and multiple rectangular input shapes")
    return {
        "split": "validation",
        "seed": SEED,
        "studies": len(pairs),
        "images": 2 * len(pairs),
        "input_shapes_hw": sorted(shapes),
        "detections": count,
        "max_box_abs_error_px": box_error,
        "max_score_abs_error": score_error,
        "box_tolerance_px": BOX_ATOL,
        "score_tolerance": SCORE_ATOL,
        "pytorch_matches_m5_predict_api": True,
    }


def benchmark(
    backend: Backend, pairs: list[tuple[Path, Path]], letterbox: LetterBox, policy_path: Path
) -> dict:
    policy, calibrator = _load_policy(policy_path)
    views = [(path,) for pair in pairs for path in pair]
    results = {}
    for label, cases in (("single_view", views), ("paired_study", pairs)):
        timings = []
        for index in range(WARMUPS + REPETITIONS):
            case = cases[index % len(cases)]
            start = perf_counter_ns()
            scores = []
            for path in case:
                tensor, original = prepare(path, letterbox)
                boxes = detections(backend(tensor), tensor.shape, original)
                scores.append(float(boxes[:, 4].max(initial=0)))
            if label == "paired_study":
                fused = pd.DataFrame({"fused_max_score": [max(scores)]})
                apply_triage_policy(
                    fused,
                    calibrator.predict(fused["fused_max_score"]),
                    negative_threshold=float(policy["negative_threshold"]),
                    positive_threshold=float(policy["positive_threshold"]),
                )
            elapsed = (perf_counter_ns() - start) / 1e6
            if index >= WARMUPS:
                timings.append(elapsed)
        results[label] = {
            "median_ms": float(np.median(timings)),
            "p95_ms": float(np.percentile(timings, 95)),
        }
    return results


def cpu_model() -> str:
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("reports/models/m5/best.pt"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/grazpedwri-dx"))
    parser.add_argument(
        "--cohort", type=Path, default=Path("data/manifests/grazpedwri_m2_cohort.csv")
    )
    parser.add_argument(
        "--policy", type=Path, default=Path("reports/predictions/m4/m4_frozen_triage_policy.json")
    )
    parser.add_argument("--model", type=Path, default=Path("reports/models/m6/yolo26n_fp32.onnx"))
    parser.add_argument("--report", type=Path, default=Path("reports/predictions/m6/m6_fp32.json"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    pairs = validation_pairs(args.cohort, args.dataset_root)
    export_checkpoint(args.checkpoint, args.model)
    print(f"Exported {args.model}", flush=True)

    reference = YOLO(str(args.checkpoint)).model.eval().float()
    reference.end2end = False
    reference.fuse(verbose=False)
    if int(reference.stride.max()) != 32:
        raise ValueError("Expected the frozen stride-32 YOLO26 checkpoint")
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = args.threads
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.model), session_options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=True, stride=32)

    @torch.inference_mode()
    def pytorch(tensor: np.ndarray) -> np.ndarray:
        return reference(torch.from_numpy(tensor))[0].numpy()

    def onnx_cpu(tensor: np.ndarray) -> np.ndarray:
        return session.run(None, {input_name: tensor})[0]

    parity = check_parity(pairs, letterbox, pytorch, onnx_cpu, YOLO(str(args.checkpoint)))
    print(f"Parity passed on {parity['images']} validation images", flush=True)
    runs = {}
    for name, backend in (("pytorch_fp32", pytorch), ("onnx_fp32", onnx_cpu)):
        runs[name] = benchmark(backend, pairs, letterbox, args.policy)
        print(f"{name}: {runs[name]}", flush=True)

    report = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "parity": parity,
        "latency": runs,
        "memory_bytes": {"host_ram": psutil.virtual_memory().total},
        "model_bytes": {
            "pytorch": args.checkpoint.stat().st_size,
            "onnx": args.model.stat().st_size,
        },
        "hardware": {
            "cpu": cpu_model(),
            "physical_cores": psutil.cpu_count(False),
            "logical_cores": psutil.cpu_count(),
            "os": platform.platform(),
        },
        "versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "protocol": {
            "batch_size": 1,
            "imgsz": SIZE,
            "confidence": CONFIDENCE,
            "external_nms_iou": NMS_IOU,
            "intra_op_threads": args.threads,
            "inter_op_threads": 1,
            "warmups_per_runtime_per_mode": WARMUPS,
            "timed_runs_per_runtime_per_mode": REPETITIONS,
            "input": "local files; repeated validation cases; filesystem cache allowed",
            "includes": "decode, normalize, resize, detect, filter, and scale boxes; "
            "paired studies also include fusion and triage",
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.report}", flush=True)


if __name__ == "__main__":
    main()
