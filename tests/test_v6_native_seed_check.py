import hashlib
from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import v6_native_seed_check as replay
from scripts import v6_reply_reduction as audit


def example():
    codes = np.random.default_rng(291205).normal(size=(5, 8, 1024)).astype(np.float32)
    exact = audit.hash_tensors([("codes", torch.from_numpy(codes))])
    plan = {
        "seed": 291205,
        "shape": [5, 8, 1024],
        "torch": "2.14.1+cu130",
        "init": exact,
        "run": "1" * 32,
    }
    meta = {
        "machine": "x86_64",
        "seed": plan["seed"],
        "shape": plan["shape"],
        "torch": plan["torch"],
        "initial": exact,
    }
    record = {
        "job": plan["run"],
        "versions": {"torch": meta["torch"]},
        "wiring": {"before": exact},
        "arms": {k: {"initial": exact} for k in ("reverse", "direct", "uniform", "original")},
    }
    return plan, meta, record, codes


def test_replay_requires_every_bit_in_every_arm():
    plan, meta, record, codes = example()
    assert replay.validate(plan, meta, record, codes) == plan["init"]
    for arm in [*record["arms"], "wiring"]:
        changed = deepcopy(record)
        if arm == "wiring":
            changed["wiring"]["before"] = "f" * 64
        else:
            changed["arms"][arm]["initial"] = "f" * 64
        with pytest.raises(ValueError):
            replay.validate(plan, meta, changed, codes)
    codes.view(np.uint32)[1, 2, 3] ^= 1
    with pytest.raises(ValueError):
        replay.validate(plan, meta, record, codes)


@pytest.mark.parametrize(
    "change",
    [
        "dtype",
        "shape",
        "seed",
        "torch",
        "machine",
        "initial",
        "job",
        "arms",
        "runtime",
        "badvalues",
    ],
)
def test_cannot_use_an_unrelated_replay(change):
    plan, meta, record, codes = example()
    if change == "dtype":
        codes = codes.astype(np.float64)
    elif change == "shape":
        codes = codes.reshape(8, 5, 1024)
    elif change == "job":
        record["job"] = "2" * 32
    elif change == "arms":
        del record["arms"]["original"]
    elif change == "runtime":
        record["versions"]["torch"] = "other"
    elif change == "badvalues":
        codes[0, 0, 1] = np.nan
    else:
        meta[change] = "other"
    with pytest.raises(ValueError):
        replay.validate(plan, meta, record, codes)


def test_preserves_other_source_locks(tmp_path):
    names = ["scripts/v6_native_code_report.py", "scripts/run_v6_native_code.py"]
    marker = tmp_path / "source.json"
    marker.write_bytes(b"header")
    complete = tmp_path / "complete.json"
    complete.write_bytes(b"result")
    config = {
        "complete": hashlib.sha256(b"result").hexdigest(),
        "source": hashlib.sha256(b"header").hexdigest(),
    }
    stamp = {
        "checks": {p.split("/")[-1]: "previous" for p in names} | {"unchanged.py": "original"},
        "files": {"x": "y"},
    }
    current = deepcopy(stamp)
    current["checks"]["v6_native_code_report.py"] = "replacement"
    assert replay.bound_source(tmp_path, config, current, stamp["checks"]) == stamp
    assert current != stamp
    with pytest.raises(ValueError):
        replay.bound_source(
            tmp_path, config, current, stamp["checks"] | {"unchanged.py": "replaced"}
        )
    for path in (marker, complete):
        old = path.read_bytes()
        path.write_bytes(old + b"x")
        with pytest.raises(ValueError):
            replay.bound_source(tmp_path, config, current, stamp["checks"])
        path.write_bytes(old)
