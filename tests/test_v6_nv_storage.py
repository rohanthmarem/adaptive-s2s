import hashlib
import io

import numpy as np
import pytest

from scripts import v6_nv_archive as archive
from scripts import v6_nv_storage as storage
from scripts.v6_nv_extended import COLUMNS


class Response(io.BytesIO):
    def __init__(self, body, code, span=None):
        super().__init__(body)
        self.status = code
        self.headers = {"Content-Range": span} if span else {}


def receipt(data):
    return {"sha": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def test_resume_uses_exact_pinned_offsets_and_complete_digest(tmp_path):
    data = b"predataencoded"
    out = tmp_path / "part_1.tar.gz"
    ranges = []

    def request(req, timeout):
        ranges.append(req.get_header("Range"))
        if len(ranges) == 1:
            return Response(data[:7], 200)
        return Response(data[7:], 206, "bytes 7-13/14")

    storage.fetch("https://example.org", out, receipt(data), request)
    assert out.read_bytes() == data and ranges == [None, "bytes=7-"]
    storage.fetch("https://example.org", out, receipt(data), request)
    assert len(ranges) == 2


def test_fresh_connection_may_restart_if_server_ignores_range(tmp_path):
    data = b"abcdef"
    out = tmp_path / "part_0.tar.gz"
    calls = iter([Response(data[:3], 200), Response(data, 200)])
    storage.fetch(
        "https://example.org", out, receipt(data), lambda *a, **kw: next(calls)
    )
    assert out.read_bytes() == data


def test_corrupt_or_misaligned_server_reply_never_publishes(tmp_path):
    out = tmp_path / "part_1.tar.gz"
    calls = iter([Response(b"par", 200), Response(b"t", 206, "bytes 4-4/5")])
    with pytest.raises(ValueError):
        storage.fetch(
            "https://example.org", out, receipt(b"part"), lambda *a, **kw: next(calls)
        )
    assert not out.exists()
    with pytest.raises(ValueError):
        storage.fetch(
            "https://example.org",
            out,
            receipt(b"part"),
            lambda *a, **kw: Response(b"card", 200),
        )
    assert not out.exists()


def dataset(folder):
    table = np.zeros(6, dtype=COLUMNS)
    table["show"] = [1, 1, 2, 2, 3, 3]
    table["part"] = [1, 2, 1, 2, 1, 2]
    table["phase"] = [0, 0, 1, 1, 2, 2]
    table["targets"][:4] = np.arange(12).reshape(4, 3)
    ticks = np.array([1, 3, 5, 4, 3, 2])
    reports = []
    for k, arr in enumerate(([3, 0, 4], [1, 2, 5])):
        name = f"part_{k}"
        p = folder / (name + "_index.npy")
        index = np.array(
            [(i, ticks[i], bytes([65 + i]) * 32) for i in arr],
            dtype=[("row", "<i4"), ("ticks", "<i4"), ("pcm", "V32")],
        )
        archive.publish(p, index)
        chunks = []
        for j, rows in enumerate((arr[:1], arr[1:])):
            dest = folder / f"{name}_{j}.npy"
            data = np.concatenate(
                [np.full((ticks[i], 4, 42), i + 1, dtype=np.float16) for i in rows]
            )
            archive.publish(dest, data)
            chunks.append(
                {
                    "file": dest.name,
                    "sha": archive.sha(dest),
                    "clips": len(rows),
                    "ticks": len(data),
                }
            )
        reports.append(
            {
                "limited": False,
                "index": p.name,
                "checksum": archive.sha(p),
                "shards": chunks,
                "kept": len(index),
            }
        )
    return table, reports


@pytest.mark.parametrize("cold", [False, True])
def test_streamed_shards_preserve_indices_and_blind_membership(tmp_path, cold):
    table, reports = dataset(tmp_path)
    storage.validate(table, {"train": [2, 1], "dev": [2, 1], "hold": [2, 1]})
    sets = storage.pack(tmp_path, reports, table, "cpu", cold_evaluation=cold)
    for k, part in enumerate(sets):
        assert set(part.rows) == {2 * k, 2 * k + 1}
        for i, row in enumerate(part.rows):
            x, valid, y, group = part.batch([i])
            assert np.all(x.numpy() == row + 1)
            assert valid.all() and x.size(1) == valid.size(1) * 4
            assert group.item() == table["show"][row]
            assert np.array_equal(y[0].numpy(), table["targets"][row])
    x, m, _, _ = sets[0].batch([0, 1])
    assert x.shape == (2, 12, 42)
    assert x[0, 4:].count_nonzero() == 0
    assert m.sum() == 4


def test_leaking_targets_or_shared_show_are_rejected(tmp_path):
    table, _ = dataset(tmp_path)
    sizes = {"train": [2, 1], "dev": [2, 1], "hold": [2, 1]}
    table["targets"][-1] = 1
    with pytest.raises(ValueError):
        storage.validate(table, sizes)
    table["targets"][-1] = 0
    table["show"][2:4] = 1
    with pytest.raises(ValueError):
        storage.validate(table, sizes)


def test_exclude_whole_conflicting_recordings_before_deduplicating_independent_clips():
    table = np.zeros(10, dtype=COLUMNS)
    table["show"] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    table["phase"] = [0, 0, 1, 1, 2, 2, 0, 0, 1, 1]
    order = np.array([3, 6, 1, 7, 8, 0, 2, 4, 5, 9])
    pcm = np.array(
        [b"p", b"q", b"r", b"p", b"a", b"b", b"s", b"s", b"z", b"k"], dtype="V32"
    )
    retained, audit = archive.exclusions(
        order, pcm[order], table, np.array([b"b"], dtype="V32")
    )
    assert sorted(order[retained].tolist()) == [6, 8, 9]
    assert audit["shared_shows"] == [1, 2]
    assert audit["prior_shows"] == [3]
    assert audit["repeated"] == 1
    assert audit["dropped"] == 7


def test_converter_concurrency_reserves_room_for_all_features_and_respects_cpu():
    gib = 2**30
    source = [i * gib for i in [16, 13, 12, 12, 10, 8, 6]]
    assert storage.concurrency(89 * gib, source, 2) == 2
    assert storage.concurrency(89 * gib, source, 8) == 6
    assert storage.concurrency(36 * gib, source, 5) == 1
    with pytest.raises(ValueError):
        storage.concurrency(32 * gib, source, 8)


def test_piped_conversion_flushes_worker_traceback_before_reporting_failure(capsys):
    import subprocess
    import sys

    with pytest.raises(subprocess.CalledProcessError):
        storage.run_worker(
            [sys.executable, "-c", "raise ValueError('damaged wave')"], None, "chunk"
        )
    assert "chunk ValueError: damaged wave" in capsys.readouterr().out


def test_width_review_matches_the_bound_plan(tmp_path):
    import json
    from pathlib import Path

    plans = Path("experiments/encoder_v6")
    nv = json.loads((plans / "nv_extended.json").read_bytes())
    for file in ("nv_width_audio.json", "nv_width.json"):
        (tmp_path / file).write_bytes((plans / file).read_bytes())
    assert storage.audit_required(tmp_path, nv)
    altered = tmp_path / "nv_width.json"
    altered.write_bytes(altered.read_bytes() + b" ")
    with pytest.raises(ValueError, match="duration"):
        storage.audit_required(tmp_path, nv)
