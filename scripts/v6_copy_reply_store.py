from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.v6_cache import digest
from scripts.v6_prosem import committed as sha
from scripts.v6_rav_ratings_data import committed


PLAN = Path("experiments/encoder_v6/copy_reply_plan.json")
PROTOCOL = "cfb5abbb85cce84f0ac1df7f7cd64b1206ac880e22ea85dbfa7ca88218f4568c"
FIT = PLAN.with_name("copy_reply_fit.json")
PRED = PLAN.with_name("copy_reply_predictions.json")
SCORE = PLAN.with_name("copy_reply_score.json")
ROOT = Path("out/encoder_v6")
WORK = ROOT / "copy_reply"
STATE = WORK / "state.npz"
FORECASTS = WORK / "predictions.npz"
FILES = (
    "scripts/v6_copy_reply.py", "scripts/v6_copy_reply_training.py", "scripts/v6_copy_reply_fit.py",
    "scripts/v6_copy_reply_capture.py", "scripts/v6_copy_reply_store.py", "scripts/v6_copy_reply_run.py",
    "scripts/v6_copy_reply_score.py", "scripts/v6_copy_reply_speech.py",
    "tests/test_v6_copy_reply.py", "tests/test_v6_copy_reply_stages.py",
    "scripts/v6_fact_pointer_report.py", "scripts/v6_fact_pointer.py", "scripts/run_v6_fact_pointer.py",
    "scripts/v6_free_reply_inputs.py", "scripts/v6_grounded_inputs.py", "scripts/v6_factor_choice.py",
    "scripts/v6_reversal_data.py", "scripts/v6_reversal_metrics.py",
    "experiments/encoder_v6/licensed_choice_plan.json", "experiments/encoder_v6/reversal_plan.json",
    "experiments/encoder_v6/reversal_rubric.json", "experiments/encoder_v6/tone_memory_fit_plan.json",
    "experiments/encoder_v6/factor_choice_plan.json",
)
MAX_RSS = 480 * 1024 ** 2


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def signature():
    if sha(PLAN) != PROTOCOL:
        raise ValueError("Changed P63 preregistration")
    plan = committed(PLAN)
    if plan["promotion"] or any(sha(Path(k)) != h for k, h in plan["pins"].items()):
        raise ValueError("Changed P63 dependencies")
    return {"plan": PROTOCOL, "source": {k: sha(Path(k)) for k in FILES}}


def fingerprint(arrays):
    h = hashlib.sha256()
    for key, values in sorted(arrays.items()):
        if (
            type(values) is not np.ndarray or values.dtype.kind not in "ifbu"
            or not values.size or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite numeric artifact")
        h.update(_encoded([key, values.dtype.str, values.shape]))
        h.update(values.tobytes(order="C"))
    return h.hexdigest()


def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    size = peak if sys.platform == "darwin" else 1024 * peak
    if not 0 < size <= MAX_RSS:
        raise MemoryError("Exceeded P63 stage budget")
    return size


def check_cost(record):
    if (
        type(record["peak_rss_bytes"]) is not int or not 0 < record["peak_rss_bytes"] <= MAX_RSS
        or type(record["seconds"]) is not float or not 0 < record["seconds"] < math.inf
        or record["numpy"] != np.__version__
    ):
        raise ValueError("Invalid stage cost or NumPy mismatch")


def local(path):
    if path.resolve() != path.absolute() or path.is_symlink():
        raise ValueError("Redirected local path")
    return path


def unused(*paths):
    if any(local(p).exists() for p in paths):
        raise FileExistsError("Expected a new P63 stage")


def _create(path, writer):
    unused(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, delete=False, prefix=".partial.")
    try:
        with temp:
            writer(temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.link(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def publish(path, receipt):
    data = json.dumps(receipt, indent=2, allow_nan=False).encode() + b"\n"
    _create(path, lambda f: f.write(data))


def archive(path, arrays, record):
    if "receipt" in arrays or record["arrays"] != fingerprint(arrays):
        raise ValueError("Unbound P63 packet")
    raw = np.frombuffer(_encoded(record), np.uint8)
    _create(path, lambda f: np.savez(f, receipt=raw, **arrays))


def fields(path, sha256, keys):
    if digest(local(path)) != sha256:
        raise ValueError("Changed upstream packet")
    with np.load(path, allow_pickle=False) as z:
        if len(z.files) != len(set(z.files)):
            raise ValueError("Duplicate fields in upstream packet")
        return {k: z[k] for k in keys}


def read(path, keys, binding, seal=None):
    value = digest(local(path))
    if seal is not None and seal["sha"] != value:
        raise ValueError("Changed P63 packet")
    if path.stat().st_size > 32 * 1024 ** 2:
        raise ValueError("Oversize P63 packet")
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted([*keys, "receipt"]):
            raise ValueError("Unexpected P63 packet fields")
        raw = z["receipt"]
        if raw.ndim != 1 or raw.dtype != np.uint8 or raw.size > 65536:
            raise ValueError("Invalid packet receipt")
        record = json.loads(raw.tobytes())
        arrays = {k: z[k] for k in keys}
    check_cost(record)
    lock = record | {"sha": value}
    if (
        _encoded(record) != raw.tobytes() or record["binding"] != binding or "sha" in record
        or record["arrays"] != fingerprint(arrays)
        or record["bytes"] != sum(a.nbytes for a in arrays.values())
        or (seal is not None and _encoded(lock) != _encoded(seal))
    ):
        raise ValueError("Unmatched P63 dependency, receipt or payload")
    return arrays, lock


def p46_packets(*keys):
    proof = committed(PLAN.with_name("free_reply_predictions.json"))
    path = ROOT / "free_reply" / "runs" / proof["job"] / "replies.npz"
    return fields(path, proof["record"]["outputs"][path.name], keys)


def prompt_packet(name, keys):
    if name in ("train", "p46"):
        report, directory = "free_reply_inputs.json", "free_reply"
        split = "train" if name == "train" else "dev"
    elif name in ("p45", "novel"):
        report, directory, split = "tone_memory_inputs.json", "tone_memory_inputs", name
    else:
        raise ValueError("Unknown prompt split")
    proof = committed(PLAN.with_name(report))["tables"][split]
    values = fields(ROOT / directory / f"{split}.npz", proof["sha"], keys)
    if any(len(v) != proof["rows"] for v in values.values()):
        raise ValueError("Changed prompt count")
    return values


def means(values, rows):
    if values.dtype != np.float32 or values.shape != (3, rows) or not np.isfinite(values).all():
        raise ValueError("Expected three frozen P46 heads")
    result = values.mean(0, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite P46 reader margin")
    return result
