"""Package the frozen Milestone 5 test cohort and M4 policy for Kaggle inference.

The archive deliberately contains no validation prediction table and no train/validation cohort.
It is only for running the already selected checkpoint on the untouched internal-test images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INCLUDE = (
    "pyproject.toml",
    "src/fractureguard",
    "scripts/run_m5_inference.py",
    "scripts/run_m5_degradation_inference.py",
    "data/manifests/grazpedwri_m5_test_cohort.csv",
    "reports/predictions/m4/m4_frozen_triage_policy.json",
)
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def _files(root: Path) -> list[Path]:
    files: list[Path] = []
    for entry in INCLUDE:
        path = root / entry
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                child
                for child in sorted(path.rglob("*"))
                if child.is_file() and not SKIP_PARTS.intersection(child.parts)
            )
        else:
            raise FileNotFoundError(f"Required M5 bundle input missing: {path}")
    return files


def build_bundle(root: Path, output: Path) -> dict[str, object]:
    files = _files(root)
    manifest = {
        "bundle": "fractureguard_m5_test_only",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
        archive.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "work" / "kaggle" / "fractureguard_m5_bundle.zip",
    )
    args = parser.parse_args()
    manifest = build_bundle(args.project_root.resolve(), args.output)
    print(f"Bundle: {args.output} ({len(manifest['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
