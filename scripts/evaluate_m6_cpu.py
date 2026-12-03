"""Measure one CPU runtime per process, then compare both ONNX models on the M5 test set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import torch
import torchvision
from run_m6_fp32 import (
    CONFIDENCE,
    REPETITIONS,
    SIZE,
    WARMUPS,
    Backend,
    benchmark,
    cpu_model,
    detections,
    prepare,
    validation_pairs,
)
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.metrics import ap_per_class, box_iou

from fractureguard.data.training_data import _resolve_source_image
from fractureguard.data.visual_audit import _fracture_boxes
from fractureguard.evaluation.m5 import (
    apply_frozen_m5_policy,
    build_m5_study_predictions,
    build_m5_view_prediction_table,
    summarize_m5_cohort,
    summarize_m5_triage,
)

MODELS = {
    "pytorch_fp32": Path("reports/models/m5/best.pt"),
    "onnx_fp32": Path("reports/models/m6/yolo26n_fp32.onnx"),
    "onnx_int8": Path("reports/models/m6/yolo26n_int8.onnx"),
}
TEST = Path("data/manifests/grazpedwri_m5_test_cohort.csv")
TRAIN_VAL = Path("data/manifests/grazpedwri_m2_cohort.csv")
POLICY = Path("reports/predictions/m4/m4_frozen_triage_policy.json")
OUT = Path("reports/predictions/m6")
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
BOX_SCORE_FLOOR = 0.001


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_backend(runtime: str, threads: int) -> Backend:
    if runtime == "pytorch_fp32":
        model = YOLO(str(MODELS[runtime])).model.eval().float()
        model.end2end = False
        model.fuse(verbose=False)

        @torch.inference_mode()
        def infer(tensor: np.ndarray) -> np.ndarray:
            return model(torch.from_numpy(tensor))[0].numpy()

        return infer
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(MODELS[runtime]), options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    def infer_onnx(tensor: np.ndarray) -> np.ndarray:
        return session.run(None, {input_name: tensor})[0]

    return infer_onnx


def benchmark_one(runtime: str, threads: int, dataset: Path, letterbox: LetterBox) -> None:
    pairs = validation_pairs(TRAIN_VAL, dataset)
    path = MODELS[runtime]
    backend = load_backend(runtime, threads)
    latency = benchmark(backend, pairs, letterbox, POLICY)
    memory = psutil.Process().memory_info()
    if not hasattr(memory, "peak_wset"):
        raise RuntimeError("This benchmark records the Windows process peak working set")
    result = {
        "runtime": runtime,
        "cpu": cpu_model(),
        "threads": threads,
        "warmups_per_mode": WARMUPS,
        "timed_runs_per_mode": REPETITIONS,
        "latency": latency,
        "peak_working_set_bytes": memory.peak_wset,
        "model_bytes": path.stat().st_size,
        "model_sha256": sha256(path),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnxruntime": ort.__version__,
    }
    save_json(OUT / f"m6_benchmark_{runtime}.json", result)
    print(json.dumps(result), flush=True)


def match_boxes(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Match one fracture class in descending confidence order at each IoU threshold."""
    correct = np.zeros((len(predictions), len(IOU_THRESHOLDS)), dtype=bool)
    if len(targets) == 0 or len(predictions) == 0:
        return correct
    overlaps = box_iou(torch.from_numpy(targets), torch.from_numpy(predictions[:, :4])).numpy()
    used = np.zeros((len(targets), len(IOU_THRESHOLDS)), dtype=bool)
    columns = np.arange(len(IOU_THRESHOLDS))
    for index in np.argsort(-predictions[:, 4], kind="stable"):
        available = np.where(used, 0, overlaps[:, index, None])
        best = available.argmax(axis=0)
        correct[index] = available[best, columns] >= IOU_THRESHOLDS
        used[best, columns] |= correct[index]
    return correct


def evaluate(threads: int, dataset: Path, letterbox: LetterBox) -> None:
    benchmarks = {
        name: json.loads((OUT / f"m6_benchmark_{name}.json").read_text(encoding="utf-8"))
        for name in MODELS
    }
    for name, record in benchmarks.items():
        if record["threads"] != threads or record["model_sha256"] != sha256(MODELS[name]):
            raise ValueError(f"Saved benchmark settings or model hash differ for {name}")
    calibration = json.loads((OUT / "m6_int8_calibration.json").read_text(encoding="utf-8"))
    if (
        calibration["split"] != "train"
        or calibration["fp32_sha256"] != benchmarks["onnx_fp32"]["model_sha256"]
        or calibration["int8_sha256"] != benchmarks["onnx_int8"]["model_sha256"]
    ):
        raise ValueError("The evaluated models must match the training-only INT8 export")

    cohort = pd.read_csv(TEST)
    cohort_counts = summarize_m5_cohort(cohort)
    if (
        cohort_counts["images"] != 1561
        or cohort_counts["patients"] != 715
        or cohort_counts["studies"] != 826
        or cohort["image_id"].duplicated().any()
        or not cohort["m5_split"].eq("test").all()
        or set(cohort["image_id"]) & set(calibration["image_ids"])
    ):
        raise ValueError("Expected the complete, isolated M5 test cohort")
    backends = {name: load_backend(name, threads) for name in ("onnx_fp32", "onnx_int8")}
    records = {name: [] for name in backends}
    correct = {name: [] for name in backends}
    targets_total = 0
    for index, row in enumerate(cohort.itertuples(index=False), start=1):
        tensor, original = prepare(_resolve_source_image(dataset, row.image_path), letterbox)
        targets = np.asarray(_fracture_boxes(dataset / row.label_path), dtype=np.float32).reshape(
            -1, 4
        )
        if len(targets) != row.fracture_box_count:
            raise ValueError(f"Annotation differs from the frozen cohort for {row.image_id}")
        targets_total += len(targets)
        for name, backend in backends.items():
            boxes = detections(backend(tensor), tensor.shape, original, confidence=BOX_SCORE_FLOOR)
            correct[name].append(match_boxes(boxes, targets))
            records[name].extend((row.image_id, *box[:5]) for box in boxes.tolist())
        if index % 200 == 0 or index == len(cohort):
            print(f"Scored both models on {index}/{len(cohort)} test X-rays", flush=True)

    metrics = {}
    studies = {}
    for name, rows in records.items():
        boxes = pd.DataFrame(rows, columns=["image_id", "x1", "y1", "x2", "y2", "confidence"])
        box_ap = ap_per_class(
            np.concatenate(correct[name]),
            boxes["confidence"].to_numpy(),
            np.zeros(len(boxes)),
            np.zeros(targets_total),
        )[5][0]
        views = build_m5_view_prediction_table(
            cohort, boxes.loc[boxes["confidence"].gt(CONFIDENCE)]
        )
        study_table = apply_frozen_m5_policy(build_m5_study_predictions(views), POLICY)
        if len(views) != len(cohort) or len(study_table) != cohort_counts["studies"]:
            raise ValueError(f"Evaluation dropped views or studies for {name}")
        truth = study_table["study_fracture_visible"]
        probability = study_table["calibrated_probability"]
        metrics[name] = {
            "lesion_ap50": float(box_ap[0]),
            "lesion_ap50_95": float(box_ap.mean()),
            "image_auroc": float(roc_auc_score(views["fracture_visible"], views["view_score"])),
            "study_auroc": float(roc_auc_score(truth, probability)),
            "study_average_precision": float(average_precision_score(truth, probability)),
            "study_brier": float(brier_score_loss(truth, probability)),
            "triage": summarize_m5_triage(study_table),
        }
        studies[name] = study_table.set_index("study_id")["triage_decision"]
        boxes.to_csv(OUT / f"m6_{name}_detections.csv", index=False)
        study_table.to_csv(OUT / f"m6_{name}_studies.csv", index=False)

    fp32, int8 = studies["onnx_fp32"].align(studies["onnx_int8"], join="inner")
    if len(fp32) != cohort_counts["studies"]:
        raise ValueError("The two predictions must use exactly the same studies")
    result = {
        "scope": "frozen_internal_test_and_windows_cpu_benchmarks",
        "cohort": {**cohort_counts, "annotated_fracture_boxes": targets_total},
        "test_sha256": sha256(TEST),
        "policy_sha256": sha256(POLICY),
        "lesion_score_floor": BOX_SCORE_FLOOR,
        "triage_score_floor": CONFIDENCE,
        "changed_study_decisions": int(fp32.ne(int8).sum()),
        "transitions_fp32_to_int8": pd.crosstab(fp32, int8).to_dict(orient="index"),
        "accuracy": metrics,
        "benchmarks": benchmarks,
    }
    save_json(OUT / "m6_cpu_comparison.json", result)
    print(
        json.dumps({"accuracy": metrics, "changed_studies": result["changed_study_decisions"]}),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=MODELS, help="Benchmark one runtime in isolation")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/grazpedwri-dx"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=True, stride=32)
    if args.benchmark:
        benchmark_one(args.benchmark, args.threads, args.dataset_root, letterbox)
    else:
        evaluate(args.threads, args.dataset_root, letterbox)


if __name__ == "__main__":
    main()
