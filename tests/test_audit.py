from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from fractureguard.data.audit import (
    audit_images,
    exclude_audited_paths,
    merge_audit_files,
    select_shard,
    sha256_file,
    summarize_audit,
)


def test_sha256_is_stable(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"fractureguard")
    assert sha256_file(sample) == sha256_file(sample)
    assert len(sha256_file(sample)) == 64


def test_audit_records_image_properties(tmp_path: Path) -> None:
    image_path = tmp_path / "case.png"
    Image.new("L", (32, 48), color=128).save(image_path)
    output_path = tmp_path / "audit.csv"

    frame = audit_images(tmp_path, "test", output_path)
    summary = summarize_audit(frame)

    assert output_path.exists()
    assert summary["images"] == 1
    assert summary["read_errors"] == 0
    assert frame.iloc[0]["width"] == 32
    assert frame.iloc[0]["height"] == 48
    assert frame.iloc[0]["source_bit_depth"] == 8


def test_audit_detects_exact_duplicates(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("L", (16, 16), color=42).save(first)
    second.write_bytes(first.read_bytes())

    frame = audit_images(tmp_path, "test", tmp_path / "audit.csv")
    summary = summarize_audit(frame)

    assert summary["duplicate_files"] == 2


def test_select_shard_is_complete_and_non_overlapping(tmp_path: Path) -> None:
    paths = [tmp_path / f"{index}.png" for index in range(10)]
    shards = [select_shard(paths, index, 3) for index in range(3)]
    assert sorted(path for shard in shards for path in shard) == paths
    assert not (set(shards[0]) & set(shards[1]))


def test_exclude_audited_paths_uses_relative_paths(tmp_path: Path) -> None:
    root = tmp_path / "images"
    root.mkdir()
    first = root / "first.png"
    second = root / "second.png"
    first.touch()
    second.touch()
    audit_csv = tmp_path / "existing.csv"
    pd.DataFrame({"image_path": ["first.png"]}).to_csv(audit_csv, index=False)

    remaining = exclude_audited_paths([first, second], root, audit_csv)

    assert remaining == [second]


def test_merge_audits_rejects_duplicate_rows(tmp_path: Path) -> None:
    image = tmp_path / "case.png"
    Image.new("L", (8, 8), color=1).save(image)
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    audit_images(tmp_path, "test", first, paths=[image])
    audit_images(tmp_path, "test", second, paths=[image])
    with pytest.raises(ValueError, match="duplicate"):
        merge_audit_files([first, second], tmp_path / "merged.csv")
