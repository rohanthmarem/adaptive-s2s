from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_crosswave_bank as bank


@pytest.fixture
def panel(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    output = tmp_path / "vectors"
    output.mkdir()
    shared = {"plan": "listening", "split": "development"}
    seal = {"blocks": [], "rows": 5, "inputs": shared}
    wf = {"rows": 5, "parts": {}, "inputs": {"split": "development", "arm": "wf"}}
    blocks = []
    for lo, hi in [(0, 2), (2, 5)]:
        key = f"{lo:05d}.npz"
        size = hi - lo
        order = {"rows": str(lo), "offset": lo, "ticks": [2] * size, "group": 0}
        meta = bank.portable.disk.packet(tmp_path, lo).with_suffix(".json")
        meta.parent.mkdir()
        meta.write_text(
            json.dumps({"inputs": {"source": shared, **order}, "sha": "f" * 64})
        )
        seal["blocks"].append(
            {
                "lo": lo,
                "hi": hi,
                "ticks": 2 * size,
                "group": 0,
                "sha": "f" * 64,
                "local": bank.digest(meta),
            }
        )
        ref = reference / f"{lo:05d}.json"
        ref.write_text(json.dumps({"inputs": wf["inputs"] | order, "sha": "c" * 64}))
        wf["parts"][key] = "c" * 64
        path = output / key
        np.savez(
            path,
            **{
                k: np.full((size, 2560), 100 * j + lo, np.float32)
                for j, k in enumerate(bank.pool.KEYS)
            },
        )
        blocks.append((lo, hi, path, bank.digest(path)))
    return tmp_path, reference, seal, wf, blocks


def test_one_column_matches_verified_all_column_hashes(panel):
    source = bank.verify_blocks(*panel)
    assert set(source["hashes"]) == set(bank.pool.KEYS)
    for j, k in enumerate(bank.pool.KEYS):
        x = bank.column(panel[-1], k, 5, source["hashes"][k])
        assert x.shape == (5, 2560)
        np.testing.assert_array_equal(x[:, 0], [j * 100] * 2 + [j * 100 + 2] * 3)
    with pytest.raises(ValueError):
        bank.column(panel[-1], "x15", 5, source["hashes"]["x18"])


@pytest.mark.parametrize(
    "fault",
    [
        "inverted",
        "prefix",
        "linked",
        "gap",
        "overlap",
        "ticks",
        "group",
        "names",
        "source",
        "local",
        "changed",
        "extra",
        "empty",
        "wrong_dtype",
        "nan",
        "wrong_width",
        "renamed",
        "sha",
        "repeat",
    ],
)
def test_refuses_mismatch_between_roster_and_anonymous_result(panel, fault):
    root, ref, seal, wf, blocks = panel
    lo, hi, path, sha = blocks[1]
    if fault == "inverted":
        blocks.reverse()
    elif fault == "prefix":
        blocks.pop()
    elif fault == "linked":
        dest = path.with_suffix(".link")
        dest.symlink_to(path)
        blocks[1] = lo, hi, dest, sha
    elif fault in ("gap", "overlap"):
        blocks[1] = (lo + (1 if fault == "gap" else -1), hi, path, sha)
    elif fault in ("ticks", "group", "names"):
        marker = ref / "00002.json"
        obj = json.loads(marker.read_bytes())
        key = "rows" if fault == "names" else fault
        obj["inputs"][key] = "edited"
        marker.write_text(json.dumps(obj))
    elif fault == "source":
        seal["inputs"] = {"plan": "changed"}
    elif fault == "local":
        seal["blocks"][0]["local"] = "c" * 64
    elif fault == "changed":
        path.write_bytes(b"altered")
    elif fault == "sha":
        blocks[1] = lo, hi, path, "0" * 64
    elif fault == "repeat":
        blocks[1] = lo, hi, blocks[0][2], blocks[0][3]
    else:
        with np.load(path) as pack:
            data = dict(pack)
        if fault == "extra":
            data["names"] = np.arange(3)
        elif fault == "empty":
            data.pop("x8")
        elif fault == "nan":
            data["x8"][0, 0] = np.nan
        elif fault == "wrong_dtype":
            data["xr18"] = data["xr18"].astype("f2")
        elif fault == "wrong_width":
            data["x12"] = data["x12"][:, :-1]
        elif fault == "renamed":
            data["x20"] = data.pop("x15")
        else:
            raise AssertionError
        np.savez(path, **data)
        blocks[1] = lo, hi, path, bank.digest(path)
    with pytest.raises(ValueError):
        bank.verify_blocks(root, ref, seal, wf, blocks)


def test_fixed_anchors_only(monkeypatch):
    x = np.zeros((4, 3), np.float32)
    y = np.ones((4, 7), np.float32)
    ctx = SimpleNamespace(
        protocol=lambda: {"anchor": "old", "subspace": "last"},
        pinned=lambda split: {"anchored": "d", "domain": split},
        bank=SimpleNamespace(src=SimpleNamespace(read=lambda *a: x)),
        previous=SimpleNamespace(
            vectors=lambda *a: y, bank=SimpleNamespace(subspace=lambda x, *a: x)
        ),
        PLAN={"widths": {"small": 3, "wide_delta": 7}},
    )
    old = {
        "rows": 4,
        "original": {"inputs": {"anchored": "d", "domain": "development"}},
        "hashes": {"small": bank.hash_array(x), "wide_delta": bank.hash_array(y)},
    }
    values = bank.anchors("development", ctx, old)
    assert tuple(values) == ("small", "wide_delta")
    with pytest.raises(ValueError):
        bank.anchors("test", ctx, old)
    y[0, 1] = 2
    with pytest.raises(ValueError):
        bank.anchors("development", ctx, old)
