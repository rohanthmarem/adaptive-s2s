import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_reply_pilot.adapters import header


def fixture(path, offsets=(0, 12), size=12):
    value = json.dumps({"a": {"data_offsets": offsets, "shape": [2, 3], "dtype": "BF16"}}).encode()
    path.write_bytes(len(value).to_bytes(8, "little") + value + bytes(size))
    return 8 + len(value)


def test_metadata_only_checks_contiguity_and_storage_size(tmp_path):
    path = tmp_path / "model.safetensors"
    length = fixture(path)
    tensors, summary = header(path, "BF16")
    assert summary["parameters"] == 6 and summary["metadata_bytes_read"] == length
    assert list(tensors) == ["a"]
    with pytest.raises(ValueError):
        header(path, "F32")
    for offsets, size in (((1, 13), 13), ((0, 11), 11), ((0, 12), 11)):
        fixture(path, offsets, size)
        with pytest.raises(ValueError):
            header(path, "BF16")
    path.write_bytes((10**9).to_bytes(8, "little"))
    with pytest.raises(ValueError):
        header(path, "BF16")
