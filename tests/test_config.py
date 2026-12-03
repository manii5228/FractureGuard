from __future__ import annotations

import pytest

from fractureguard.config import load_dataset_config
from fractureguard.data.figshare import md5_file, md5_prefix, select_inventory_files


def test_primary_dataset_config() -> None:
    config = load_dataset_config("grazpedwri")
    assert config["figshare_article_id"] == 14825193
    assert config["role"] == "primary"


def test_unknown_dataset_raises() -> None:
    with pytest.raises(KeyError):
        load_dataset_config("does-not-exist")


def test_select_inventory_files_preserves_requested_order() -> None:
    inventory = {
        "files": [
            {"name": "a.zip", "size_bytes": 1},
            {"name": "b.csv", "size_bytes": 2},
        ]
    }
    selected = select_inventory_files(inventory, ["b.csv", "a.zip"])
    assert [item["name"] for item in selected] == ["b.csv", "a.zip"]


def test_select_inventory_files_rejects_unknown_name() -> None:
    with pytest.raises(KeyError):
        select_inventory_files({"files": [{"name": "known.zip"}]}, ["missing.zip"])


def test_md5_prefix_ignores_trailing_bytes(tmp_path) -> None:
    sample = tmp_path / "sample.part"
    sample.write_bytes(b"valid-archive" + b"trailing-junk")
    expected = tmp_path / "expected.zip"
    expected.write_bytes(b"valid-archive")
    assert md5_prefix(sample, len(b"valid-archive")) == md5_file(expected)
