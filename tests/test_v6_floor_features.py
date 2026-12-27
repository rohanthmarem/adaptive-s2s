import json

import numpy as np
import pytest

from scripts import v6_floor_features as floor


def manifest(tmp_path, frames):
    path = tmp_path / "windows.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "id": str(i),
                    "meeting": "ES2004a",
                    "split": "fit",
                    "start_frame": a,
                    "end_frame": b,
                }
            )
            + "\n"
            for i, (a, b) in enumerate(frames)
        )
    )
    return path


def test_export_keeps_manifest_order_groups_and_end_alignment(tmp_path):
    path = manifest(tmp_path, [(1, 9), (7, 11), (3, 15)])
    data = np.arange(20 * 42, dtype=np.float16).reshape(-1, 42)
    np.save(tmp_path / "ES2004a.npy", data)
    rows = floor.load(path)
    batches = list(floor.blocks(tmp_path, rows, 2))
    assert len(batches) == 2
    assert batches[0][1].shape == (2, 8, 42)
    assert batches[0][0] == [2, 1]
    np.testing.assert_array_equal(batches[0][1][1, :4], data[7:11])
    assert not batches[0][1][1, 4:].any()
    np.testing.assert_array_equal(batches[1][1][0], data[3:15])


@pytest.mark.parametrize("bounds", [[(-1, 3)], [(1, 1)], [(1, 4)], [(1, 65)]])
def test_refuse_bad_window_or_partial_tick(tmp_path, bounds):
    with pytest.raises(ValueError):
        floor.load(manifest(tmp_path, bounds))
